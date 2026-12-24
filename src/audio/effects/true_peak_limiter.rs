use super::config::{AudioEffectConfig, TruePeakLimiterConfig};
use super::processor::{sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec};
use super::smoothing::OnePoleSmoother;
use std::f64::consts::PI;

const OVERSAMPLING: usize = 4;
const TAPS_PER_PHASE: usize = 16;
const PROTOTYPE_LEN: usize = OVERSAMPLING * TAPS_PER_PHASE;
const KAISER_BETA: f64 = 8.6;

const LOOKAHEAD_FRAMES: usize = 240;
const INTERPOLATION_DELAY_FRAMES: usize = 8;
const LATENCY_FRAMES: usize = LOOKAHEAD_FRAMES + INTERPOLATION_DELAY_FRAMES;
const SAFETY_MARGIN_DB: f64 = 0.1;
const PARAMETER_SMOOTH_MS: f32 = 20.0;
const PEAK_FLOOR: f64 = 1.0e-12;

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
    ///
    /// Test-only: asserts the design math. The limiter itself only needs
    /// `reconstructed_peak`, so this is compiled out of non-test builds.
    #[cfg(test)]
    pub(crate) fn phase_sum(&self, phase: usize) -> f32 {
        self.phases[phase].iter().sum::<f64>() as f32
    }

    /// The reconstructed prototype coefficient at prototype index `i`.
    ///
    /// Test-only, like `phase_sum`: used to assert prototype symmetry and
    /// finiteness, not by the limiter's processing path.
    #[cfg(test)]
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
///
/// Test-only verification meter: it lets the limiter tests check the output
/// against the ceiling without reusing the limiter's own gain path. Nothing in
/// the shipped library calls it, so it is compiled out of non-test builds.
#[cfg(test)]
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

/// Stereo-linked true-peak limiter with 5 ms lookahead and 4x inter-sample
/// detection. Reported latency is a fixed 248 frames; tail is zero.
#[derive(Debug)]
pub struct TruePeakLimiterProcessor {
    config: TruePeakLimiterConfig,
    prepared: bool,
    interpolator: PolyphaseInterpolator,
    history_left: [f64; TAPS_PER_PHASE],
    history_right: [f64; TAPS_PER_PHASE],
    audio_left: Vec<f32>,
    audio_right: Vec<f32>,
    audio_position: usize,
    control: Vec<f32>,
    control_position: usize,
    gain: f64,
    reported_reduction_db: f32,
    ceiling_db: OnePoleSmoother,
    release_ms: OnePoleSmoother,
}

impl TruePeakLimiterProcessor {
    pub fn new(config: TruePeakLimiterConfig) -> Self {
        Self {
            interpolator: PolyphaseInterpolator::design(),
            ceiling_db: OnePoleSmoother::new(config.ceiling_dbtp),
            release_ms: OnePoleSmoother::new(config.release_ms),
            config,
            prepared: false,
            history_left: [0.0; TAPS_PER_PHASE],
            history_right: [0.0; TAPS_PER_PHASE],
            audio_left: Vec::new(),
            audio_right: Vec::new(),
            audio_position: 0,
            control: Vec::new(),
            control_position: 0,
            gain: 1.0,
            reported_reduction_db: 0.0,
        }
    }

    pub fn gain_reduction_db(&self) -> f32 {
        self.reported_reduction_db
    }

    fn reset_state(&mut self) {
        self.history_left = [0.0; TAPS_PER_PHASE];
        self.history_right = [0.0; TAPS_PER_PHASE];
        for sample in &mut self.audio_left {
            *sample = 0.0;
        }
        for sample in &mut self.audio_right {
            *sample = 0.0;
        }
        for gain in &mut self.control {
            *gain = 1.0;
        }
        self.audio_position = 0;
        self.control_position = 0;
        self.gain = 1.0;
        self.reported_reduction_db = 0.0;
        self.ceiling_db.reset(self.config.ceiling_dbtp);
        self.release_ms.reset(self.config.release_ms);
    }
}
impl AudioProcessor for TruePeakLimiterProcessor {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
        spec.validate()?;
        validate_config(&self.config)?;
        self.audio_left = vec![0.0; LATENCY_FRAMES];
        self.audio_right = vec![0.0; LATENCY_FRAMES];
        self.control = vec![1.0; LOOKAHEAD_FRAMES];
        self.prepared = true;
        self.reset_state();
        Ok(())
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        assert_eq!(
            left.len(),
            right.len(),
            "audio channels must have equal lengths"
        );
        assert!(
            left.len() <= ProcessSpec::internal().max_block_frames,
            "audio block exceeds prepared maximum"
        );
        debug_assert!(self.prepared);
        for (left, right) in left.iter_mut().zip(right.iter_mut()) {
            let clean_left = sanitize_sample(*left) as f64;
            let clean_right = sanitize_sample(*right) as f64;
            for k in (1..TAPS_PER_PHASE).rev() {
                self.history_left[k] = self.history_left[k - 1];
                self.history_right[k] = self.history_right[k - 1];
            }
            self.history_left[0] = clean_left;
            self.history_right[0] = clean_right;
            let peak = clean_left
                .abs()
                .max(clean_right.abs())
                .max(self.interpolator.reconstructed_peak(&self.history_left))
                .max(self.interpolator.reconstructed_peak(&self.history_right));
            let ceiling_db = self.ceiling_db.next() as f64;
            let release_ms = self.release_ms.next() as f64;
            let target = 10.0_f64.powf((ceiling_db - SAFETY_MARGIN_DB) / 20.0);
            let required = (target / peak.max(PEAK_FLOOR)).min(1.0);
            if required < self.gain {
                self.gain = required;
            } else {
                let coefficient = (-1.0 / (release_ms * 0.001 * 48_000.0)).exp();
                self.gain = required + coefficient * (self.gain - required);
            }
            if (1.0 - self.gain).abs() < 1e-20 {
                self.gain = 1.0;
            }
            self.reported_reduction_db = (20.0 * self.gain.max(PEAK_FLOOR).log10()) as f32;
            // Delay the control signal by the lookahead (240 frames): read the
            // oldest gain out of the ring before overwriting that slot with the
            // gain just computed. Audio is delayed 8 frames more (248 total) so
            // the applied gain lands on the crest the interpolator's group delay
            // measured it from.
            let delayed_gain = self.control[self.control_position] as f64;
            self.control[self.control_position] = self.gain as f32;
            self.control_position = (self.control_position + 1) % LOOKAHEAD_FRAMES;
            let delayed_left = self.audio_left[self.audio_position] as f64;
            let delayed_right = self.audio_right[self.audio_position] as f64;
            self.audio_left[self.audio_position] = clean_left as f32;
            self.audio_right[self.audio_position] = clean_right as f32;
            self.audio_position = (self.audio_position + 1) % LATENCY_FRAMES;
            *left = sanitize_sample((delayed_left * delayed_gain) as f32);
            *right = sanitize_sample((delayed_right * delayed_gain) as f32);
        }
    }
    fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
        let AudioEffectConfig::TruePeakLimiter(config) = config else {
            return Err(AudioProcessError::InvalidConfiguration(
                "true-peak limiter requires true-peak limiter configuration",
            ));
        };
        validate_config(config)?;
        self.ceiling_db
            .set_target(config.ceiling_dbtp, PARAMETER_SMOOTH_MS, 48_000.0);
        self.release_ms
            .set_target(config.release_ms, PARAMETER_SMOOTH_MS, 48_000.0);
        self.config = config.clone();
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_state();
    }
    fn latency_frames(&self) -> usize {
        LATENCY_FRAMES
    }
    fn tail_frames(&self) -> usize {
        0
    }
}

fn validate_config(config: &TruePeakLimiterConfig) -> Result<(), AudioProcessError> {
    let valid = config.ceiling_dbtp.is_finite()
        && (-12.0..=0.0).contains(&config.ceiling_dbtp)
        && config.release_ms.is_finite()
        && (20.0..=1_000.0).contains(&config.release_ms);
    if valid {
        Ok(())
    } else {
        Err(AudioProcessError::InvalidConfiguration(
            "invalid true-peak limiter configuration",
        ))
    }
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
            .map(|n| (amplitude * (2.0 * PI * frequency_hz * n as f64 / sample_rate).sin()) as f32)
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
        let sample_peak = left
            .iter()
            .chain(&right)
            .fold(0.0_f32, |p, s| p.max(s.abs()));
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
                let sample_peak = left
                    .iter()
                    .chain(&right)
                    .fold(0.0_f32, |p, s| p.max(s.abs()));
                let true_peak = measure_true_peak_4x(&left, &right);
                assert!(true_peak.is_finite());
                assert!(
                    true_peak >= sample_peak,
                    "{frequency} Hz phase {phase}: {true_peak} < {sample_peak}"
                );
            }
        }
    }

    fn prepared_default() -> TruePeakLimiterProcessor {
        let mut limiter = TruePeakLimiterProcessor::new(TruePeakLimiterConfig::default());
        limiter.prepare(ProcessSpec::internal()).unwrap();
        limiter
    }

    fn process_repeated(
        processor: &mut TruePeakLimiterProcessor,
        left: &mut [f32],
        right: &mut [f32],
        parts: &[usize],
    ) {
        let mut offset = 0;
        let mut part = 0;
        while offset < left.len() {
            let frames = parts[part % parts.len()].min(left.len() - offset);
            processor.process(
                &mut left[offset..offset + frames],
                &mut right[offset..offset + frames],
            );
            offset += frames;
            part += 1;
        }
    }

    /// Render `left`/`right`, then push `LATENCY_FRAMES` of silence so every input
    /// sample has emerged, and drop the leading `LATENCY_FRAMES` startup outputs so
    /// index 0 of the returned pair is the limiter's response to input frame 0.
    fn render_with_latency_flush(
        processor: &mut TruePeakLimiterProcessor,
        left: &[f32],
        right: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out_left = left.to_vec();
        out_left.extend(std::iter::repeat(0.0).take(LATENCY_FRAMES));
        let mut out_right = right.to_vec();
        out_right.extend(std::iter::repeat(0.0).take(LATENCY_FRAMES));
        process_repeated(processor, &mut out_left, &mut out_right, &[2_048]);
        (
            out_left.split_off(LATENCY_FRAMES),
            out_right.split_off(LATENCY_FRAMES),
        )
    }

    #[test]
    fn impulse_latency_is_exactly_248_frames() {
        // 0.25 sits well below the ceiling target, so the gain never leaves 1.0 and
        // the processor is a pure 248-frame delay for this input.
        let mut limiter = prepared_default();
        let mut left = vec![0.0_f32; 300];
        let mut right = vec![0.0_f32; 300];
        left[0] = 0.25;
        right[0] = 0.25;
        limiter.process(&mut left, &mut right);
        assert!(left[..LATENCY_FRAMES].iter().all(|&s| s == 0.0));
        assert!(right[..LATENCY_FRAMES].iter().all(|&s| s == 0.0));
        assert_eq!(left[LATENCY_FRAMES], 0.25);
        assert_eq!(right[LATENCY_FRAMES], 0.25);
    }

    #[test]
    fn processed_true_peak_stays_within_ceiling_tolerance() {
        for frequency in [10_000.0, 14_000.0, 17_000.0, 20_000.0, 22_000.0] {
            for phase in [0.0, 0.37, 1.13] {
                let (left, right) = sine_with_phase(frequency, phase, 2.0, 48_000);
                let mut limiter = prepared_default();
                let (out_left, out_right) = render_with_latency_flush(&mut limiter, &left, &right);
                // Measure from the start: the output opens with the 248-frame
                // delay-line preroll (silence), so the meter's sliding history is
                // warm by the time real signal arrives. Slicing into the middle of
                // a running signal instead cold-starts the meter, and the implicit
                // zero->signal step at the slice boundary makes the finite sinc ring
                // ~0.25 dB above the true continuous peak — an artifact of the
                // discontinuity, which never occurs in continuous playback.
                let steady_peak = measure_true_peak_4x(&out_left, &out_right);
                let peak_db = 20.0 * steady_peak.max(1.0e-12).log10();
                assert!(
                    peak_db <= -0.95,
                    "{frequency} Hz phase {phase}: {peak_db} dBTP over ceiling"
                );
            }
        }
    }

    #[test]
    fn stereo_ratio_is_preserved() {
        let mut limiter = prepared_default();
        let left = vec![1.0_f32; 48_000];
        let right = vec![0.25_f32; 48_000];
        let (out_left, out_right) = render_with_latency_flush(&mut limiter, &left, &right);
        for i in 1_000..2_000 {
            assert!((out_left[i] / out_right[i] - 4.0).abs() < 1e-4);
        }
    }

    #[test]
    fn gain_reduction_attacks_on_the_first_over_ceiling_frame() {
        let mut limiter = prepared_default();
        let mut quiet_left = vec![0.5_f32; 64];
        let mut quiet_right = quiet_left.clone();
        limiter.process(&mut quiet_left, &mut quiet_right);
        assert_eq!(limiter.gain_reduction_db(), 0.0);
        let mut loud_left = [2.0_f32];
        let mut loud_right = [2.0_f32];
        limiter.process(&mut loud_left, &mut loud_right);
        assert!(limiter.gain_reduction_db() < -1.0);
    }

    #[test]
    fn release_recovers_monotonically() {
        let mut limiter = prepared_default();
        let mut loud_left = [2.0_f32];
        let mut loud_right = [2.0_f32];
        limiter.process(&mut loud_left, &mut loud_right);
        let attacked = limiter.gain_reduction_db();
        let mut previous = attacked;
        for _ in 0..2_000 {
            let mut silence_left = [0.0_f32];
            let mut silence_right = [0.0_f32];
            limiter.process(&mut silence_left, &mut silence_right);
            let now = limiter.gain_reduction_db();
            assert!(
                now >= previous - 1e-6,
                "release moved backwards: {now} < {previous}"
            );
            previous = now;
        }
        assert!(previous > attacked + 1.0);
    }

    #[test]
    fn sub_ceiling_dc_is_unity_after_latency() {
        let mut limiter = prepared_default();
        let left = vec![0.5_f32; 1_000];
        let right = vec![0.5_f32; 1_000];
        let (out_left, out_right) = render_with_latency_flush(&mut limiter, &left, &right);
        assert!(out_left.iter().all(|&s| (s - 0.5).abs() < 1e-6));
        assert!(out_right.iter().all(|&s| (s - 0.5).abs() < 1e-6));
    }

    #[test]
    fn silence_and_non_finite_input_stay_finite() {
        let mut limiter = prepared_default();
        let mut left = vec![0.0, 1e-30, f32::NAN, f32::INFINITY, f32::MAX, 2.0];
        let mut right = vec![0.0, -1e-30, f32::NEG_INFINITY, 0.5, -f32::MAX, 2.0];
        limiter.process(&mut left, &mut right);
        assert!(left.iter().chain(&right).all(|s| s.is_finite()));
        assert!(limiter.gain_reduction_db().is_finite());
    }

    #[test]
    fn reset_repeats_the_same_render() {
        let mut limiter = prepared_default();
        let (source_left, source_right) = sine_with_phase(2_000.0, 0.3, 1.5, 4_096);
        let mut first_left = source_left.clone();
        let mut first_right = source_right.clone();
        process_repeated(&mut limiter, &mut first_left, &mut first_right, &[2_048]);
        limiter.reset();
        let mut second_left = source_left;
        let mut second_right = source_right;
        process_repeated(&mut limiter, &mut second_left, &mut second_right, &[2_048]);
        assert_eq!(first_left, second_left);
        assert_eq!(first_right, second_right);
    }

    #[test]
    fn irregular_partitions_match_one_block_within_1e_6() {
        let (source_left, source_right) = sine_with_phase(3_000.0, 0.9, 1.5, 48_000);
        let mut whole_left = source_left.clone();
        let mut whole_right = source_right.clone();
        let mut split_left = source_left;
        let mut split_right = source_right;
        process_repeated(
            &mut prepared_default(),
            &mut whole_left,
            &mut whole_right,
            &[2_048],
        );
        process_repeated(
            &mut prepared_default(),
            &mut split_left,
            &mut split_right,
            &[1, 17, 511, 2_048],
        );
        for ((a, b), (c, d)) in whole_left
            .iter()
            .zip(&split_left)
            .zip(whole_right.iter().zip(&split_right))
        {
            assert!((a - b).abs() <= 1e-6);
            assert!((c - d).abs() <= 1e-6);
        }
    }

    #[test]
    fn update_rejects_wrong_variant_and_keeps_no_tail() {
        let mut limiter = prepared_default();
        assert!(limiter
            .update_config(&AudioEffectConfig::LegacySoftLimiter)
            .is_err());
        assert_eq!(limiter.latency_frames(), LATENCY_FRAMES);
        assert_eq!(limiter.tail_frames(), 0);
        let mut replacement = TruePeakLimiterConfig::default();
        replacement.ceiling_dbtp = -3.0;
        limiter
            .update_config(&AudioEffectConfig::TruePeakLimiter(replacement))
            .unwrap();
    }

    #[test]
    fn invalid_spec_and_config_are_rejected() {
        let mut limiter = TruePeakLimiterProcessor::new(TruePeakLimiterConfig::default());
        assert!(limiter
            .prepare(ProcessSpec {
                sample_rate: 44_100,
                ..ProcessSpec::internal()
            })
            .is_err());
        let mut invalid = TruePeakLimiterConfig::default();
        invalid.ceiling_dbtp = 5.0;
        assert!(prepared_default()
            .update_config(&AudioEffectConfig::TruePeakLimiter(invalid))
            .is_err());
    }
}
