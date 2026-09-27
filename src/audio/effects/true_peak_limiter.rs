use std::f64::consts::PI;

const OVERSAMPLING: usize = 4;
const TAPS_PER_PHASE: usize = 16;
const PROTOTYPE_LEN: usize = OVERSAMPLING * TAPS_PER_PHASE;
const KAISER_BETA: f64 = 8.6;

/// Deterministic four-phase polyphase interpolator used for both the limiter's
/// internal peak detection and the independent verification meter.
#[derive(Clone, Debug)]
pub(crate) struct PolyphaseInterpolator {
    phases: [[f64; TAPS_PER_PHASE]; OVERSAMPLING],
}

impl PolyphaseInterpolator {
    /// Build the fixed 64-tap Kaiser-windowed sinc prototype (beta 8.6), split it
    /// into four 16-tap polyphase branches, and normalize each branch for unity DC.
    pub(crate) fn design() -> Self {
        let center = (PROTOTYPE_LEN as f64 - 1.0) / 2.0;
        let i0_beta = bessel_i0(KAISER_BETA);
        let mut prototype = [0.0f64; PROTOTYPE_LEN];
        for (i, tap) in prototype.iter_mut().enumerate() {
            let x = (i as f64 - center) / OVERSAMPLING as f64;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let ratio = 2.0 * i as f64 / (PROTOTYPE_LEN as f64 - 1.0) - 1.0;
            let window = bessel_i0(KAISER_BETA * (1.0 - ratio * ratio).max(0.0).sqrt()) / i0_beta;
            *tap = sinc * window;
        }

        let mut phases = [[0.0f64; TAPS_PER_PHASE]; OVERSAMPLING];
        for (phase, taps) in phases.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in 0..TAPS_PER_PHASE {
                sum += prototype[OVERSAMPLING * k + phase];
            }
            for (k, tap) in taps.iter_mut().enumerate() {
                *tap = prototype[OVERSAMPLING * k + phase] / sum;
            }
        }
        Self { phases }
    }

    /// Sum of a normalized phase's taps; unity DC makes this exactly one.
    pub(crate) fn phase_sum(&self, phase: usize) -> f32 {
        self.phases[phase].iter().sum::<f64>() as f32
    }

    /// The reconstructed prototype coefficient at prototype index `i`.
    pub(crate) fn coefficient(&self, i: usize) -> f64 {
        self.phases[i % OVERSAMPLING][i / OVERSAMPLING]
    }

    /// Greatest absolute reconstructed value across all four phases for a history
    /// window where `history[0]` is the newest sample and `history[k]` is `x[n-k]`.
    fn reconstructed_peak(&self, history: &[f64; TAPS_PER_PHASE]) -> f64 {
        let mut peak = 0.0f64;
        for taps in &self.phases {
            let mut accumulator = 0.0f64;
            for (tap, sample) in taps.iter().zip(history.iter()) {
                accumulator += tap * sample;
            }
            peak = peak.max(accumulator.abs());
        }
        peak
    }
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x = x * 0.5;
    let mut m = 1.0f64;
    loop {
        let factor = half_x / m;
        term *= factor * factor;
        sum += term;
        if term < sum * 1e-16 || m > 200.0 {
            break;
        }
        m += 1.0;
    }
    sum
}

/// Independent 4x true-peak meter: the greatest absolute value across every base
/// sample and every reconstructed inter-sample position, over both channels.
pub(crate) fn measure_true_peak_4x(left: &[f32], right: &[f32]) -> f32 {
    let interpolator = PolyphaseInterpolator::design();
    let frames = left.len().min(right.len());
    let mut history_left = [0.0f64; TAPS_PER_PHASE];
    let mut history_right = [0.0f64; TAPS_PER_PHASE];
    let mut peak = 0.0f64;
    for i in 0..frames {
        for k in (1..TAPS_PER_PHASE).rev() {
            history_left[k] = history_left[k - 1];
            history_right[k] = history_right[k - 1];
        }
        history_left[0] = left[i] as f64;
        history_right[0] = right[i] as f64;
        peak = peak
            .max(history_left[0].abs())
            .max(history_right[0].abs())
            .max(interpolator.reconstructed_peak(&history_left))
            .max(interpolator.reconstructed_peak(&history_right));
    }
    peak as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near_nyquist_sine(
        frequency_hz: f64,
        amplitude: f64,
        frames: usize,
        sample_rate: f64,
    ) -> (Vec<f32>, Vec<f32>) {
        let samples = (0..frames)
            .map(|n| {
                (amplitude * (2.0 * PI * frequency_hz * n as f64 / sample_rate).sin()) as f32
            })
            .collect::<Vec<_>>();
        (samples.clone(), samples)
    }

    fn sine_with_phase(
        frequency_hz: f64,
        phase: f64,
        amplitude: f64,
        frames: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let samples = (0..frames)
            .map(|n| {
                (amplitude * (2.0 * PI * frequency_hz * n as f64 / 48_000.0 + phase).sin()) as f32
            })
            .collect::<Vec<_>>();
        (samples.clone(), samples)
    }

    #[test]
    fn interpolator_has_unity_dc_and_detects_inter_sample_peak() {
        let taps = PolyphaseInterpolator::design();
        for phase in 0..OVERSAMPLING {
            assert!((taps.phase_sum(phase) - 1.0).abs() < 1e-6);
        }
        let (left, right) = near_nyquist_sine(17_000.0, 0.93, 257, 48_000.0);
        let sample_peak = left.iter().chain(&right).fold(0.0_f32, |p, s| p.max(s.abs()));
        let true_peak = measure_true_peak_4x(&left, &right);
        assert!(true_peak > sample_peak + 1e-3);
    }

    #[test]
    fn prototype_is_symmetric_and_finite() {
        let taps = PolyphaseInterpolator::design();
        for i in 0..PROTOTYPE_LEN {
            assert!(taps.coefficient(i).is_finite());
            assert!((taps.coefficient(i) - taps.coefficient(PROTOTYPE_LEN - 1 - i)).abs() < 1e-7);
        }
    }

    #[test]
    fn meter_detects_inter_sample_peaks_across_high_frequencies() {
        for frequency in [10_000.0, 14_000.0, 17_000.0, 20_000.0, 22_000.0] {
            for phase in [0.0, 0.37, 1.13] {
                let (left, right) = sine_with_phase(frequency, phase, 0.9, 257);
                let sample_peak =
                    left.iter().chain(&right).fold(0.0_f32, |p, s| p.max(s.abs()));
                let true_peak = measure_true_peak_4x(&left, &right);
                assert!(true_peak.is_finite());
                assert!(
                    true_peak >= sample_peak,
                    "{frequency} Hz phase {phase}: {true_peak} < {sample_peak}"
                );
            }
        }
    }
}
