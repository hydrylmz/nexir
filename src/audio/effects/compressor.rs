use super::config::{AudioEffectConfig, CompressorConfig, DetectorMode};
use super::processor::{sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec};
use super::smoothing::OnePoleSmoother;

const PARAMETER_SMOOTH_MS: f32 = 20.0;
const RMS_INTEGRATION_MS: f64 = 10.0;
const MODE_TRANSITION_FRAMES: usize = 960;
const DB_FLOOR: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug)]
struct ModeTransition {
    current: f32,
    start: f32,
    target: f32,
    frame: usize,
}

impl ModeTransition {
    fn new(mode: DetectorMode) -> Self {
        let value = mode_value(mode);
        Self {
            current: value,
            start: value,
            target: value,
            frame: MODE_TRANSITION_FRAMES,
        }
    }

    fn start(&mut self, mode: DetectorMode) {
        let target = mode_value(mode);
        if target != self.target {
            self.start = self.current;
            self.target = target;
            self.frame = 0;
        }
    }

    fn next(&mut self) -> f32 {
        if self.frame >= MODE_TRANSITION_FRAMES {
            self.current = self.target;
        } else {
            let progress = self.frame as f32 / MODE_TRANSITION_FRAMES as f32;
            self.current = self.start + (self.target - self.start) * progress;
            self.frame += 1;
        }
        self.current
    }
}

fn mode_value(mode: DetectorMode) -> f32 {
    match mode {
        DetectorMode::Peak => 0.0,
        DetectorMode::Rms => 1.0,
    }
}

#[derive(Debug)]
pub struct CompressorProcessor {
    config: CompressorConfig,
    prepared: bool,
    peak_detector: f64,
    rms_power: f64,
    applied_reduction_db: f64,
    reported_reduction_db: f32,
    rms_coefficient: f64,
    mode: ModeTransition,
    threshold: OnePoleSmoother,
    ratio: OnePoleSmoother,
    knee: OnePoleSmoother,
    attack: OnePoleSmoother,
    release: OnePoleSmoother,
    makeup: OnePoleSmoother,
}

impl CompressorProcessor {
    pub fn new(config: CompressorConfig) -> Self {
        Self {
            mode: ModeTransition::new(config.detector),
            threshold: OnePoleSmoother::new(config.threshold_db),
            ratio: OnePoleSmoother::new(config.ratio),
            knee: OnePoleSmoother::new(config.knee_db),
            attack: OnePoleSmoother::new(config.attack_ms),
            release: OnePoleSmoother::new(config.release_ms),
            makeup: OnePoleSmoother::new(config.makeup_db),
            config,
            prepared: false,
            peak_detector: 0.0,
            rms_power: 0.0,
            applied_reduction_db: 0.0,
            reported_reduction_db: 0.0,
            rms_coefficient: 0.0,
        }
    }

    pub fn gain_reduction_db(&self) -> f32 {
        self.reported_reduction_db
    }

    fn reset_state(&mut self) {
        self.peak_detector = 0.0;
        self.rms_power = 0.0;
        self.applied_reduction_db = 0.0;
        self.reported_reduction_db = 0.0;
        self.mode = ModeTransition::new(self.config.detector);
        self.threshold.reset(self.config.threshold_db);
        self.ratio.reset(self.config.ratio);
        self.knee.reset(self.config.knee_db);
        self.attack.reset(self.config.attack_ms);
        self.release.reset(self.config.release_ms);
        self.makeup.reset(self.config.makeup_db);
    }
}

pub(crate) fn output_db(input_db: f32, threshold_db: f32, ratio: f32, knee_db: f32) -> f32 {
    if knee_db <= 0.0 {
        if input_db <= threshold_db {
            input_db
        } else {
            threshold_db + (input_db - threshold_db) / ratio
        }
    } else {
        let half = knee_db * 0.5;
        if input_db < threshold_db - half {
            input_db
        } else if input_db > threshold_db + half {
            threshold_db + (input_db - threshold_db) / ratio
        } else {
            let distance = input_db - threshold_db + half;
            input_db + (1.0 / ratio - 1.0) * distance * distance / (2.0 * knee_db)
        }
    }
}

impl AudioProcessor for CompressorProcessor {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
        spec.validate()?;
        validate_config(&self.config)?;
        self.rms_coefficient =
            (-1.0 / (RMS_INTEGRATION_MS * 0.001 * spec.sample_rate as f64)).exp();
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
            let peak_input = clean_left.abs().max(clean_right.abs());
            self.peak_detector = peak_input;
            let power = 0.5 * (clean_left * clean_left + clean_right * clean_right);
            self.rms_power =
                self.rms_coefficient * self.rms_power + (1.0 - self.rms_coefficient) * power;
            if self.rms_power.abs() < 1e-20 {
                self.rms_power = 0.0;
            }
            let rms_input = self.rms_power.max(0.0).sqrt();
            let rms_mix = self.mode.next() as f64;
            let detector = peak_input * (1.0 - rms_mix) + rms_input * rms_mix;

            let threshold = self.threshold.next() as f64;
            let ratio = self.ratio.next() as f64;
            let knee = self.knee.next() as f64;
            let attack_ms = self.attack.next() as f64;
            let release_ms = self.release.next() as f64;
            let makeup_db = self.makeup.next() as f64;
            let input_db = 20.0 * detector.max(DB_FLOOR).log10();
            let compressed_db =
                output_db(input_db as f32, threshold as f32, ratio as f32, knee as f32) as f64;
            let dynamic_reduction = (compressed_db - input_db).min(0.0);
            let time_ms = if dynamic_reduction < self.applied_reduction_db {
                attack_ms
            } else {
                release_ms
            };
            let coefficient = (-1.0 / (time_ms * 0.001 * 48_000.0)).exp();
            self.applied_reduction_db =
                dynamic_reduction + coefficient * (self.applied_reduction_db - dynamic_reduction);
            if self.applied_reduction_db.abs() < 1e-20 {
                self.applied_reduction_db = 0.0;
            }
            self.reported_reduction_db = self.applied_reduction_db.min(0.0) as f32;
            let gain = 10.0_f64.powf((self.applied_reduction_db + makeup_db) / 20.0);
            *left = sanitize_sample((clean_left * gain) as f32);
            *right = sanitize_sample((clean_right * gain) as f32);
        }
    }

    fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
        let AudioEffectConfig::Compressor(config) = config else {
            return Err(AudioProcessError::InvalidConfiguration(
                "compressor requires compressor configuration",
            ));
        };
        validate_config(config)?;
        self.mode.start(config.detector);
        self.threshold
            .set_target(config.threshold_db, PARAMETER_SMOOTH_MS, 48_000.0);
        self.ratio
            .set_target(config.ratio, PARAMETER_SMOOTH_MS, 48_000.0);
        self.knee
            .set_target(config.knee_db, PARAMETER_SMOOTH_MS, 48_000.0);
        self.attack
            .set_target(config.attack_ms, PARAMETER_SMOOTH_MS, 48_000.0);
        self.release
            .set_target(config.release_ms, PARAMETER_SMOOTH_MS, 48_000.0);
        self.makeup
            .set_target(config.makeup_db, PARAMETER_SMOOTH_MS, 48_000.0);
        self.config = config.clone();
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_state();
    }
    fn latency_frames(&self) -> usize {
        0
    }
    fn tail_frames(&self) -> usize {
        0
    }
}

fn validate_config(config: &CompressorConfig) -> Result<(), AudioProcessError> {
    let valid = config.threshold_db.is_finite()
        && (-60.0..=0.0).contains(&config.threshold_db)
        && config.ratio.is_finite()
        && (1.0..=20.0).contains(&config.ratio)
        && config.knee_db.is_finite()
        && (0.0..=24.0).contains(&config.knee_db)
        && config.attack_ms.is_finite()
        && (0.1..=200.0).contains(&config.attack_ms)
        && config.release_ms.is_finite()
        && (10.0..=2_000.0).contains(&config.release_ms)
        && config.makeup_db.is_finite()
        && (-12.0..=24.0).contains(&config.makeup_db);
    if valid {
        Ok(())
    } else {
        Err(AudioProcessError::InvalidConfiguration(
            "invalid compressor configuration",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepared(config: CompressorConfig) -> CompressorProcessor {
        let mut compressor = CompressorProcessor::new(config);
        compressor.prepare(ProcessSpec::internal()).unwrap();
        compressor
    }

    fn prepared_default() -> CompressorProcessor {
        prepared(CompressorConfig::default())
    }

    fn process_repeated(
        processor: &mut CompressorProcessor,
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

    #[test]
    fn hard_and_soft_knees_match_expected_transfer_points() {
        assert!((output_db(-30.0, -20.0, 4.0, 0.0) + 30.0).abs() < 1e-5);
        assert!((output_db(0.0, -20.0, 4.0, 0.0) + 15.0).abs() < 1e-5);
        let below = output_db(-23.001, -20.0, 4.0, 6.0);
        let edge = output_db(-23.0, -20.0, 4.0, 6.0);
        assert!((below - edge).abs() < 0.002);
        assert!((output_db(-17.0, -20.0, 4.0, 6.0) - (-19.25)).abs() < 1e-5);
    }

    #[test]
    fn ratio_one_is_unity() {
        let config = CompressorConfig {
            ratio: 1.0,
            detector: DetectorMode::Peak,
            ..Default::default()
        };
        let mut compressor = prepared(config);
        let mut left = vec![0.75; 2_048];
        let mut right = left.clone();
        compressor.process(&mut left, &mut right);
        assert!(left.iter().all(|&sample| (sample - 0.75).abs() < 1e-6));
        assert_eq!(compressor.gain_reduction_db(), 0.0);
    }

    #[test]
    fn soft_knee_is_continuous_at_both_edges() {
        let threshold = -20.0;
        let ratio = 4.0;
        let knee = 6.0;
        for edge in [threshold - knee * 0.5, threshold + knee * 0.5] {
            let below = output_db(edge - 0.0001, threshold, ratio, knee);
            let at = output_db(edge, threshold, ratio, knee);
            let above = output_db(edge + 0.0001, threshold, ratio, knee);
            assert!((below - at).abs() < 0.001);
            assert!((above - at).abs() < 0.001);
        }
    }

    #[test]
    fn gain_reduction_reports_applied_not_unsmoothed_target() {
        let config = CompressorConfig {
            detector: DetectorMode::Peak,
            attack_ms: 200.0,
            ..Default::default()
        };
        let mut compressor = prepared(config);
        let mut left = [1.0];
        let mut right = [1.0];
        compressor.process(&mut left, &mut right);
        assert!(compressor.gain_reduction_db() > -0.01);
        assert!(compressor.gain_reduction_db() <= 0.0);
    }

    #[test]
    fn live_update_keeps_state_and_converges_without_latency() {
        let mut compressor = prepared_default();
        let mut left = vec![1.0; 2_048];
        let mut right = left.clone();
        compressor.process(&mut left, &mut right);
        let before = left[2_047];
        let replacement = CompressorConfig {
            ratio: 1.0,
            ..Default::default()
        };
        compressor
            .update_config(&AudioEffectConfig::Compressor(replacement))
            .unwrap();
        let mut updated_left = vec![1.0; 48_000];
        let mut updated_right = updated_left.clone();
        process_repeated(
            &mut compressor,
            &mut updated_left,
            &mut updated_right,
            &[1, 2_048],
        );
        assert!(updated_left[0] <= before + 0.05);
        assert!(updated_left[47_999] > 0.99);
    }

    #[test]
    fn legal_minimum_and_maximum_blocks_process() {
        let mut compressor = prepared_default();
        let mut one_left = [0.5];
        let mut one_right = [0.25];
        compressor.process(&mut one_left, &mut one_right);
        let mut max_left = vec![0.5; 2_048];
        let mut max_right = vec![0.25; 2_048];
        compressor.process(&mut max_left, &mut max_right);
        assert!(max_left
            .iter()
            .chain(&max_right)
            .all(|sample| sample.is_finite()));
    }

    #[test]
    fn settled_full_scale_matches_minus_fifteen_dbfs() {
        let config = CompressorConfig {
            detector: DetectorMode::Peak,
            attack_ms: 0.1,
            ..Default::default()
        };
        let mut compressor = prepared(config);
        let mut left = vec![1.0; 48_000];
        let mut right = left.clone();
        process_repeated(&mut compressor, &mut left, &mut right, &[2_048]);
        let expected = 10.0_f32.powf(-13.5 / 20.0);
        assert!((left[47_999] - expected).abs() < 1e-4);
    }

    #[test]
    fn stereo_linking_preserves_channel_ratio() {
        let mut compressor = prepared_default();
        let mut left = vec![1.0; 48_000];
        let mut right = vec![0.25; 48_000];
        process_repeated(&mut compressor, &mut left, &mut right, &[2_048]);
        for i in 24_000..48_000 {
            assert!((left[i] / right[i] - 4.0).abs() < 1e-4);
        }
    }

    #[test]
    fn attack_reduces_and_release_restores_gain() {
        let config = CompressorConfig {
            detector: DetectorMode::Peak,
            attack_ms: 1.0,
            release_ms: 10.0,
            ..Default::default()
        };
        let mut compressor = prepared(config);
        let mut loud_l = vec![1.0; 2_048];
        let mut loud_r = loud_l.clone();
        compressor.process(&mut loud_l, &mut loud_r);
        assert!(loud_l[2_047] < 0.4);
        let mut quiet_l = vec![0.01; 2_048];
        let mut quiet_r = quiet_l.clone();
        compressor.process(&mut quiet_l, &mut quiet_r);
        assert!(quiet_l[2_047] > quiet_l[0]);
    }

    #[test]
    fn peak_reacts_faster_than_rms() {
        let peak_config = CompressorConfig {
            detector: DetectorMode::Peak,
            attack_ms: 0.1,
            ..Default::default()
        };
        let rms_config = CompressorConfig {
            detector: DetectorMode::Rms,
            ..peak_config.clone()
        };
        let mut peak = prepared(peak_config);
        let mut rms = prepared(rms_config);
        let mut peak_l = vec![1.0; 32];
        let mut peak_r = peak_l.clone();
        let mut rms_l = peak_l.clone();
        let mut rms_r = peak_l.clone();
        peak.process(&mut peak_l, &mut peak_r);
        rms.process(&mut rms_l, &mut rms_r);
        assert!(peak_l[31] < rms_l[31]);
    }

    #[test]
    fn legal_partitions_match_one_block_within_1e_6() {
        let source_l = (0..48_000)
            .map(|i| (i as f32 * 0.013).sin() * 0.8)
            .collect::<Vec<_>>();
        let source_r = (0..48_000)
            .map(|i| (i as f32 * 0.017).cos() * 0.6)
            .collect::<Vec<_>>();
        let mut a_l = source_l.clone();
        let mut a_r = source_r.clone();
        let mut b_l = source_l;
        let mut b_r = source_r;
        process_repeated(&mut prepared_default(), &mut a_l, &mut a_r, &[2_048]);
        process_repeated(
            &mut prepared_default(),
            &mut b_l,
            &mut b_r,
            &[1, 17, 511, 2_048],
        );
        for ((a, b), (c, d)) in a_l.iter().zip(&b_l).zip(a_r.iter().zip(&b_r)) {
            assert!((a - b).abs() <= 1e-6);
            assert!((c - d).abs() <= 1e-6);
        }
    }

    #[test]
    fn reset_repeats_the_same_render() {
        let mut compressor = prepared_default();
        let source = (0..4_096)
            .map(|i| (i as f32 * 0.07).sin())
            .collect::<Vec<_>>();
        let mut first_l = source.clone();
        let mut first_r = source.clone();
        process_repeated(&mut compressor, &mut first_l, &mut first_r, &[2_048]);
        compressor.reset();
        let mut second_l = source.clone();
        let mut second_r = source;
        process_repeated(&mut compressor, &mut second_l, &mut second_r, &[2_048]);
        assert_eq!(first_l, second_l);
        assert_eq!(first_r, second_r);
    }

    #[test]
    fn silence_denormals_and_non_finite_input_stay_finite() {
        let mut compressor = prepared_default();
        let mut left = vec![0.0, 1e-30, f32::NAN, f32::INFINITY, f32::MAX];
        let mut right = vec![0.0, -1e-30, f32::NEG_INFINITY, 0.5, -f32::MAX];
        compressor.process(&mut left, &mut right);
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
        assert!(compressor.gain_reduction_db().is_finite());
    }

    #[test]
    fn update_rejects_wrong_variant_and_reset_preserves_no_latency_or_tail() {
        let mut compressor = prepared_default();
        assert!(compressor
            .update_config(&AudioEffectConfig::LegacySoftLimiter)
            .is_err());
        assert_eq!(compressor.latency_frames(), 0);
        assert_eq!(compressor.tail_frames(), 0);
        let replacement = CompressorConfig {
            ratio: 1.0,
            ..Default::default()
        };
        compressor
            .update_config(&AudioEffectConfig::Compressor(replacement))
            .unwrap();
    }

    #[test]
    fn mode_transition_is_exact_and_coalesces_continuously() {
        let mut transition = ModeTransition::new(DetectorMode::Rms);
        transition.start(DetectorMode::Peak);
        assert_eq!(transition.next(), 1.0);
        for _ in 1..960 {
            transition.next();
        }
        assert_eq!(transition.next(), 0.0);
        transition.start(DetectorMode::Rms);
        for _ in 0..200 {
            transition.next();
        }
        let before = transition.current;
        transition.start(DetectorMode::Peak);
        assert_eq!(transition.next(), before);
    }

    #[test]
    fn invalid_spec_and_config_are_rejected() {
        let mut compressor = CompressorProcessor::new(CompressorConfig::default());
        assert!(compressor
            .prepare(ProcessSpec {
                sample_rate: 44_100,
                ..ProcessSpec::internal()
            })
            .is_err());
        let invalid = CompressorConfig {
            ratio: 0.0,
            ..Default::default()
        };
        assert!(prepared_default()
            .update_config(&AudioEffectConfig::Compressor(invalid))
            .is_err());
    }
}
