use std::collections::VecDeque;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use super::config::{AudioEffectConfig, NoiseReductionConfig};
use super::processor::{
    sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec, MAX_BLOCK_FRAMES,
};

/// STFT frame size (1,024-point FFT).
const FFT_SIZE: usize = 1024;
/// Analysis / synthesis hop (256 frames → 75 % overlap).
const HOP: usize = 256;
/// Number of overlapping frames per output sample (`FFT_SIZE / HOP`).
const OVERLAP: usize = FFT_SIZE / HOP;
/// Reported algorithmic latency (`FFT_SIZE - HOP`).
const LATENCY: usize = FFT_SIZE - HOP;
/// One-sided spectrum length (DC … Nyquist).
const NUM_BINS: usize = FFT_SIZE / 2 + 1;

/// Periodic square-root-Hann window of length [`FFT_SIZE`].
///
/// Applied as both the analysis and synthesis window, so the effective
/// per-sample weighting is `hann[n]`, whose four-tap overlap-add at hop
/// [`HOP`] is the constant 2.0 that [`WolaStereo`] divides back out.
fn sqrt_hann() -> Vec<f32> {
    (0..FFT_SIZE)
        .map(|n| {
            let hann =
                0.5 * (1.0 - (std::f64::consts::TAU * n as f64 / FFT_SIZE as f64).cos());
            hann.max(0.0).sqrt() as f32
        })
        .collect()
}

/// Stereo weighted-overlap-add engine: sliding sqrt-Hann analysis, per-channel
/// 1,024-point FFT, caller-applied spectral gain, sqrt-Hann synthesis and
/// overlap-add. Output is the input delayed by exactly [`LATENCY`] frames.
///
/// Real-time contract: every buffer is allocated up front; `push_sample`,
/// `synthesize` and `pop_sample` never allocate, plan, lock or log.
struct WolaStereo {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    analysis: Vec<f32>,
    synthesis: Vec<f32>,
    norm: [f32; HOP],
    frame_l: Vec<f32>,
    frame_r: Vec<f32>,
    spec_l: Vec<Complex32>,
    spec_r: Vec<Complex32>,
    acc_l: Vec<f32>,
    acc_r: Vec<f32>,
    out_l: VecDeque<f32>,
    out_r: VecDeque<f32>,
    /// Write head of the `frame_l`/`frame_r` input rings; also the index of the
    /// oldest stored sample, so a read starting here walks oldest → newest.
    write_pos: usize,
    /// Samples pushed since the last hop boundary; a frame is ready at [`HOP`].
    filled: usize,
}

impl WolaStereo {
    fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(FFT_SIZE);
        let inverse = planner.plan_fft_inverse(FFT_SIZE);
        let scratch_len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());

        let window = sqrt_hann();
        // Steady-state overlap-add of the squared window is constant per output
        // phase; precompute it so `synthesize` only divides.
        let mut norm = [0.0f32; HOP];
        for (s, slot) in norm.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for m in 0..OVERLAP {
                let idx = s + m * HOP;
                sum += window[idx] * window[idx];
            }
            *slot = sum;
        }

        let wola = Self {
            forward,
            inverse,
            scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            analysis: window.clone(),
            synthesis: window,
            norm,
            frame_l: vec![0.0; FFT_SIZE],
            frame_r: vec![0.0; FFT_SIZE],
            spec_l: vec![Complex32::new(0.0, 0.0); FFT_SIZE],
            spec_r: vec![Complex32::new(0.0, 0.0); FFT_SIZE],
            acc_l: vec![0.0; FFT_SIZE],
            acc_r: vec![0.0; FFT_SIZE],
            out_l: VecDeque::with_capacity(FFT_SIZE + HOP),
            out_r: VecDeque::with_capacity(FFT_SIZE + HOP),
            write_pos: 0,
            filled: 0,
        };
        wola
    }

    fn reset(&mut self) {
        self.frame_l.iter_mut().for_each(|x| *x = 0.0);
        self.frame_r.iter_mut().for_each(|x| *x = 0.0);
        self.acc_l.iter_mut().for_each(|x| *x = 0.0);
        self.acc_r.iter_mut().for_each(|x| *x = 0.0);
        self.out_l.clear();
        self.out_r.clear();
        self.write_pos = 0;
        self.filled = 0;
    }
}

/// Caller-supplied spectral processing: given the two one-sided spectra for the
/// current analysis frame (DC … Nyquist, [`NUM_BINS`] bins each), modify them in
/// place. The identity closure yields exact reconstruction.
impl WolaStereo {
    /// Append one stereo sample to the input ring. Returns `true` when a hop
    /// boundary is crossed and a full analysis frame is ready for
    /// [`synthesize`](Self::synthesize). Never allocates.
    fn push_sample(&mut self, left: f32, right: f32) -> bool {
        self.frame_l[self.write_pos] = left;
        self.frame_r[self.write_pos] = right;
        self.write_pos += 1;
        if self.write_pos == FFT_SIZE {
            self.write_pos = 0;
        }
        self.filled += 1;
        if self.filled == HOP {
            self.filled = 0;
            true
        } else {
            false
        }
    }

    /// Analyse the current [`FFT_SIZE`]-sample window with no spectral gain
    /// (identity), synthesise it, and overlap-add [`HOP`] finished output
    /// samples onto each channel's output queue.
    fn synthesize(&mut self) {
        self.process_frame(|_, _| {});
    }

    /// As [`synthesize`](Self::synthesize) but applies `gain` to each spectral
    /// pair before the inverse transform. `gain(spec_l, spec_r)` sees both
    /// one-sided spectra ([`NUM_BINS`] bins) and may modify them in place.
    fn process_frame<F>(&mut self, mut gain: F)
    where
        F: FnMut(&mut [Complex32], &mut [Complex32]),
    {
        // Windowed copy of the input ring into the complex spectra buffers,
        // oldest sample (at `write_pos`) first.
        for n in 0..FFT_SIZE {
            let idx = self.write_pos + n;
            let idx = if idx >= FFT_SIZE { idx - FFT_SIZE } else { idx };
            let w = self.analysis[n];
            self.spec_l[n] = Complex32::new(self.frame_l[idx] * w, 0.0);
            self.spec_r[n] = Complex32::new(self.frame_r[idx] * w, 0.0);
        }

        self.forward
            .process_with_scratch(&mut self.spec_l, &mut self.scratch);
        self.forward
            .process_with_scratch(&mut self.spec_r, &mut self.scratch);

        // Hand the caller the one-sided spectra; mirror the conjugate half back
        // so the inverse transform stays real.
        gain(&mut self.spec_l[..NUM_BINS], &mut self.spec_r[..NUM_BINS]);
        for bin in 1..(NUM_BINS - 1) {
            self.spec_l[FFT_SIZE - bin] = self.spec_l[bin].conj();
            self.spec_r[FFT_SIZE - bin] = self.spec_r[bin].conj();
        }

        self.inverse
            .process_with_scratch(&mut self.spec_l, &mut self.scratch);
        self.inverse
            .process_with_scratch(&mut self.spec_r, &mut self.scratch);

        // Overlap-add the synthesis-windowed, FFT-normalised real part.
        let scale = 1.0 / FFT_SIZE as f32;
        for n in 0..FFT_SIZE {
            let w = self.synthesis[n] * scale;
            self.acc_l[n] += self.spec_l[n].re * w;
            self.acc_r[n] += self.spec_r[n].re * w;
        }

        // The first HOP samples of the accumulator are complete; emit them
        // (dividing out the steady-state window overlap-add) and shift the rest
        // down, zeroing the exposed tail.
        for n in 0..HOP {
            let norm = self.norm[n];
            let out_l = if norm > 0.0 { self.acc_l[n] / norm } else { 0.0 };
            let out_r = if norm > 0.0 { self.acc_r[n] / norm } else { 0.0 };
            self.out_l.push_back(out_l);
            self.out_r.push_back(out_r);
        }
        self.acc_l.copy_within(HOP.., 0);
        self.acc_r.copy_within(HOP.., 0);
        for n in (FFT_SIZE - HOP)..FFT_SIZE {
            self.acc_l[n] = 0.0;
            self.acc_r[n] = 0.0;
        }
    }

    /// Pop one finished output sample pair, or silence if the output queue is
    /// empty.
    ///
    /// [`NoiseReductionProcessor::process`] drains the queue only after pushing
    /// an entire block, so the queue is never read ahead of production and the
    /// realised group delay stays at exactly [`LATENCY`] — see that method for
    /// why interleaving a pop per push would inflate it to `FFT_SIZE - 1`.
    fn pop_sample(&mut self) -> (f32, f32) {
        let left = self.out_l.pop_front().unwrap_or(0.0);
        let right = self.out_r.pop_front().unwrap_or(0.0);
        (left, right)
    }
}

/// Constant-power dry/wet gains: `dry = cos(mix * pi/2)`, `wet = sin(mix * pi/2)`.
fn constant_power_gains(mix_ratio: f32) -> (f32, f32) {
    let angle = mix_ratio.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// Stereo-linked spectral noise reducer. A fixed [`WolaStereo`] pipeline delays
/// the signal by exactly [`LATENCY`] frames; the processed (wet) path is blended
/// against a latency-matched copy of the dry input with constant-power mix.
///
/// Task 1 applies identity spectral gain (perfect reconstruction); the
/// subwindow-minimum estimator and spectral gate are layered on in Task 2.
pub struct NoiseReductionProcessor {
    config: NoiseReductionConfig,
    prepared: bool,
    wola: WolaStereo,
    /// Dry input delayed to align with the wet path's [`LATENCY`] frames.
    dry_l: VecDeque<f32>,
    dry_r: VecDeque<f32>,
    dry_gain: f32,
    wet_gain: f32,
}

impl NoiseReductionProcessor {
    pub fn new(config: NoiseReductionConfig) -> Self {
        let (dry_gain, wet_gain) = constant_power_gains(config.mix_ratio);
        Self {
            config,
            prepared: false,
            wola: WolaStereo::new(),
            dry_l: VecDeque::with_capacity(LATENCY + MAX_BLOCK_FRAMES),
            dry_r: VecDeque::with_capacity(LATENCY + MAX_BLOCK_FRAMES),
            dry_gain,
            wet_gain,
        }
    }

    fn reset_state(&mut self) {
        self.wola.reset();
        self.dry_l.clear();
        self.dry_r.clear();
        for _ in 0..LATENCY {
            self.dry_l.push_back(0.0);
            self.dry_r.push_back(0.0);
        }
    }
}

impl AudioProcessor for NoiseReductionProcessor {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
        spec.validate()?;
        validate_config(&self.config)?;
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
            left.len() <= MAX_BLOCK_FRAMES,
            "audio block exceeds prepared maximum"
        );
        debug_assert!(self.prepared);
        // Push every input sample into the WOLA (firing an analysis/synthesis at
        // each hop boundary) BEFORE draining any output. The weighted-overlap-add
        // only produces finished samples HOP at a time, so interleaving a pop
        // after each push would let consumption lead production during start-up
        // and inflate the realised group delay from LATENCY to the intrinsic
        // `FFT_SIZE - 1`. Draining the whole block after the pushes keeps the
        // realised delay at exactly LATENCY, matching the dry ring below.
        for (&l, &r) in left.iter().zip(right.iter()) {
            let input_left = sanitize_sample(l);
            let input_right = sanitize_sample(r);
            self.dry_l.push_back(input_left);
            self.dry_r.push_back(input_right);
            if self.wola.push_sample(input_left, input_right) {
                // Task 1: identity spectral gain — perfect reconstruction.
                self.wola.synthesize();
            }
        }
        for (left, right) in left.iter_mut().zip(right.iter_mut()) {
            let (wet_left, wet_right) = self.wola.pop_sample();
            let dry_left = self.dry_l.pop_front().unwrap_or(0.0);
            let dry_right = self.dry_r.pop_front().unwrap_or(0.0);
            *left = sanitize_sample(self.dry_gain * dry_left + self.wet_gain * wet_left);
            *right = sanitize_sample(self.dry_gain * dry_right + self.wet_gain * wet_right);
        }
    }

    fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
        let AudioEffectConfig::NoiseReduction(config) = config else {
            return Err(AudioProcessError::InvalidConfiguration(
                "noise reduction requires noise reduction configuration",
            ));
        };
        validate_config(config)?;
        let (dry_gain, wet_gain) = constant_power_gains(config.mix_ratio);
        self.dry_gain = dry_gain;
        self.wet_gain = wet_gain;
        self.config = config.clone();
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_state();
    }

    fn latency_frames(&self) -> usize {
        LATENCY
    }

    fn tail_frames(&self) -> usize {
        0
    }
}

fn validate_config(config: &NoiseReductionConfig) -> Result<(), AudioProcessError> {
    let valid = config.threshold_above_estimate_db.is_finite()
        && (-10.0..=30.0).contains(&config.threshold_above_estimate_db)
        && config.maximum_reduction_db.is_finite()
        && (0.0..=40.0).contains(&config.maximum_reduction_db)
        && config.gain_attack_ms.is_finite()
        && (1.0..=100.0).contains(&config.gain_attack_ms)
        && config.gain_release_ms.is_finite()
        && (20.0..=1_000.0).contains(&config.gain_release_ms)
        && config.frequency_smoothing_radius <= 4
        && config.mix_ratio.is_finite()
        && (0.0..=1.0).contains(&config.mix_ratio);
    if valid {
        Ok(())
    } else {
        Err(AudioProcessError::InvalidConfiguration(
            "invalid noise reduction configuration",
        ))
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Construct a reducer and prepare it with the internal stereo spec.
    fn prepared_with(config: NoiseReductionConfig) -> NoiseReductionProcessor {
        let mut reducer = NoiseReductionProcessor::new(config);
        reducer
            .prepare(ProcessSpec::internal())
            .expect("internal spec prepares");
        reducer
    }

    fn prepared_default() -> NoiseReductionProcessor {
        prepared_with(NoiseReductionConfig::default())
    }

    /// Deterministic pseudo-random samples in [-1, 1] from a fixed xorshift64
    /// seed, so every render is byte-for-byte reproducible.
    fn deterministic_noise(frames: usize) -> Vec<f32> {
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut out = Vec::with_capacity(frames);
        for _ in 0..frames {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // High 24 bits mapped onto [-1, 1].
            let unit = ((state >> 40) as f64) / ((1u64 << 24) as f64);
            out.push((unit * 2.0 - 1.0) as f32);
        }
        out
    }

    /// Process the planar input in 2,048-frame chunks, then flush
    /// `latency + tail` zero frames (also chunked) so the delayed output is
    /// fully drained. Returns both channels.
    fn render_and_flush(
        processor: &mut NoiseReductionProcessor,
        left_in: &[f32],
        right_in: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(left_in.len(), right_in.len());
        let max_block = ProcessSpec::internal().max_block_frames;
        let flush = processor.latency_frames() + processor.tail_frames();
        let total = left_in.len() + flush;

        let mut left = Vec::with_capacity(total);
        let mut right = Vec::with_capacity(total);
        left.extend_from_slice(left_in);
        right.extend_from_slice(right_in);
        left.resize(total, 0.0);
        right.resize(total, 0.0);

        let mut start = 0;
        while start < total {
            let end = (start + max_block).min(total);
            let (l, r) = (&mut left[start..end], &mut right[start..end]);
            processor.process(l, r);
            start = end;
        }
        (left, right)
    }

    #[allow(dead_code)]
    fn rms(samples: &[f32]) -> f32 {
        let sum: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
        (sum / samples.len() as f64).sqrt() as f32
    }

    #[test]
    fn zero_reduction_reconstructs_after_exact_latency() {
        let mut reducer = prepared_with(NoiseReductionConfig {
            maximum_reduction_db: 0.0,
            mix_ratio: 1.0,
            ..Default::default()
        });
        let input = deterministic_noise(48_000);
        let (left, _) = render_and_flush(&mut reducer, &input, &input);
        assert_eq!(reducer.latency_frames(), 768);
        for i in 768..input.len() {
            assert!(
                (left[i] - input[i - 768]).abs() < 1e-4,
                "sample {i}: {} vs {}",
                left[i],
                input[i - 768]
            );
        }
    }

    #[test]
    fn silence_stays_finite_and_silent() {
        let mut reducer = prepared_default();
        let input = vec![0.0f32; 48_000];
        let (left, right) = render_and_flush(&mut reducer, &input, &input);
        for (&l, &r) in left.iter().zip(right.iter()) {
            assert!(l.is_finite() && r.is_finite());
            assert_eq!(l, 0.0);
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn impulse_peak_is_at_frame_768() {
        let mut reducer = prepared_with(NoiseReductionConfig {
            maximum_reduction_db: 0.0,
            mix_ratio: 1.0,
            ..Default::default()
        });
        let mut input = vec![0.0f32; 4_096];
        input[0] = 1.0;
        let (left, _) = render_and_flush(&mut reducer, &input, &input);
        let peak = left
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(peak, 768);
    }

    #[test]
    fn reset_repeats_the_same_render() {
        let mut reducer = prepared_default();
        let input = deterministic_noise(20_000);
        let (first, _) = render_and_flush(&mut reducer, &input, &input);
        reducer.reset();
        let (second, _) = render_and_flush(&mut reducer, &input, &input);
        assert_eq!(first.len(), second.len());
        for i in 0..first.len() {
            assert!((first[i] - second[i]).abs() < 1e-6, "sample {i}");
        }
    }

    #[test]
    fn block_lengths_1_256_1024_2048_are_accepted() {
        let mut reducer = prepared_default();
        let input = deterministic_noise(8_192);
        for &block in &[1usize, 256, 1024, 2048] {
            reducer.reset();
            let mut start = 0;
            while start < input.len() {
                let end = (start + block).min(input.len());
                let mut l = input[start..end].to_vec();
                let mut r = input[start..end].to_vec();
                reducer.process(&mut l, &mut r);
                for (&lv, &rv) in l.iter().zip(r.iter()) {
                    assert!(lv.is_finite() && rv.is_finite(), "block {block}");
                }
                start = end;
            }
        }
    }
}

