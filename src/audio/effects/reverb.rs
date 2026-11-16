use super::config::ReverbConfig;
use super::processor::{
    sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec, MAX_TAIL_FRAMES,
};

const COMB_LENGTHS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_LENGTHS: [usize; 4] = [556, 441, 341, 225];
const FIXED_GAIN: f32 = 0.015;
const ALLPASS_FEEDBACK: f32 = 0.5;

#[derive(Debug)]
struct Comb {
    buffer: Vec<f32>,
    index: usize,
    filter_store: f32,
}

impl Comb {
    fn new(length: usize) -> Self {
        Self {
            buffer: vec![0.0; length],
            index: 0,
            filter_store: 0.0,
        }
    }

    fn process(&mut self, input: f32, feedback: f32, damping: f32) -> f32 {
        let output = self.buffer[self.index];
        self.filter_store = output * (1.0 - damping) + self.filter_store * damping;
        self.buffer[self.index] = input + self.filter_store * feedback;
        self.index += 1;
        if self.index == self.buffer.len() {
            self.index = 0;
        }
        sanitize_sample(output)
    }

    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
        self.filter_store = 0.0;
    }
}

#[derive(Debug)]
struct Allpass {
    buffer: Vec<f32>,
    index: usize,
}

impl Allpass {
    fn new(length: usize) -> Self {
        Self {
            buffer: vec![0.0; length],
            index: 0,
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        let delayed = self.buffer[self.index];
        let output = delayed - input;
        self.buffer[self.index] = input + delayed * ALLPASS_FEEDBACK;
        self.index += 1;
        if self.index == self.buffer.len() {
            self.index = 0;
        }
        sanitize_sample(output)
    }

    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
    }
}

#[derive(Debug)]
pub struct ReverbProcessor {
    config: ReverbConfig,
    prepared: bool,
    combs_left: Vec<Comb>,
    combs_right: Vec<Comb>,
    allpasses_left: Vec<Allpass>,
    allpasses_right: Vec<Allpass>,
    feedback: f32,
    damping: f32,
    width: f32,
    dry_gain: f32,
    wet_gain: f32,
}

impl ReverbProcessor {
    pub fn new(config: ReverbConfig) -> Self {
        let mut processor = Self {
            config,
            prepared: false,
            combs_left: COMB_LENGTHS.into_iter().map(Comb::new).collect(),
            combs_right: COMB_LENGTHS.into_iter().map(Comb::new).collect(),
            allpasses_left: ALLPASS_LENGTHS.into_iter().map(Allpass::new).collect(),
            allpasses_right: ALLPASS_LENGTHS.into_iter().map(Allpass::new).collect(),
            feedback: 0.0,
            damping: 0.0,
            width: 1.0,
            dry_gain: 0.75,
            wet_gain: 0.25,
        };
        processor.apply_config();
        processor
    }

    fn apply_config(&mut self) {
        self.feedback = 0.7 + self.config.room_size.clamp(0.0, 1.0) * 0.28;
        self.damping = self.config.damping.clamp(0.0, 1.0) * 0.9;
        self.width = self.config.stereo_width.clamp(0.0, 1.0);
        self.wet_gain = self.config.mix_ratio.clamp(0.0, 1.0);
        self.dry_gain = 1.0 - self.wet_gain;
    }

    fn reset_state(&mut self) {
        for comb in self
            .combs_left
            .iter_mut()
            .chain(self.combs_right.iter_mut())
        {
            comb.reset();
        }
        for allpass in self
            .allpasses_left
            .iter_mut()
            .chain(self.allpasses_right.iter_mut())
        {
            allpass.reset();
        }
    }

    fn process_channel(
        combs: &mut [Comb],
        allpasses: &mut [Allpass],
        input: f32,
        feedback: f32,
        damping: f32,
    ) -> f32 {
        let mut output = 0.0;
        for comb in combs {
            output += comb.process(input * FIXED_GAIN, feedback, damping);
        }
        for allpass in allpasses {
            output = allpass.process(output);
        }
        sanitize_sample(output * 0.125)
    }
}

impl AudioProcessor for ReverbProcessor {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
        spec.validate()?;
        if !self.config.room_size.is_finite()
            || !(0.0..=1.0).contains(&self.config.room_size)
            || !self.config.damping.is_finite()
            || !(0.0..=1.0).contains(&self.config.damping)
            || !self.config.stereo_width.is_finite()
            || !(0.0..=1.0).contains(&self.config.stereo_width)
            || !self.config.mix_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.config.mix_ratio)
        {
            return Err(AudioProcessError::InvalidConfiguration(
                "invalid reverb configuration",
            ));
        }
        self.apply_config();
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
            let input_left = sanitize_sample(*left).clamp(-1.0, 1.0);
            let input_right = sanitize_sample(*right).clamp(-1.0, 1.0);
            let wet_left = Self::process_channel(
                &mut self.combs_left,
                &mut self.allpasses_left,
                input_left,
                self.feedback,
                self.damping,
            );
            let wet_right = Self::process_channel(
                &mut self.combs_right,
                &mut self.allpasses_right,
                input_right,
                self.feedback,
                self.damping,
            );
            let mid = 0.5 * (wet_left + wet_right);
            let side = 0.5 * (wet_left - wet_right) * self.width;
            *left = sanitize_sample(self.dry_gain * input_left + self.wet_gain * (mid + side));
            *right = sanitize_sample(self.dry_gain * input_right + self.wet_gain * (mid - side));
        }
    }

    fn update_config(
        &mut self,
        config: &super::config::AudioEffectConfig,
    ) -> Result<(), AudioProcessError> {
        let super::config::AudioEffectConfig::Reverb(config) = config else {
            return Err(AudioProcessError::InvalidConfiguration(
                "reverb requires reverb configuration",
            ));
        };
        if !config.room_size.is_finite()
            || !(0.0..=1.0).contains(&config.room_size)
            || !config.damping.is_finite()
            || !(0.0..=1.0).contains(&config.damping)
            || !config.stereo_width.is_finite()
            || !(0.0..=1.0).contains(&config.stereo_width)
            || !config.mix_ratio.is_finite()
            || !(0.0..=1.0).contains(&config.mix_ratio)
        {
            return Err(AudioProcessError::InvalidConfiguration(
                "invalid reverb configuration",
            ));
        }
        self.config = config.clone();
        self.apply_config();
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_state();
    }

    fn latency_frames(&self) -> usize {
        0
    }

    fn tail_frames(&self) -> usize {
        let decay = self.feedback.max(1.0e-6) as f64;
        let repeats = (1.0e-4_f64.ln() / decay.ln()).ceil().max(1.0) as usize;
        repeats
            .saturating_mul(*COMB_LENGTHS.iter().max().unwrap_or(&0))
            .min(MAX_TAIL_FRAMES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::effects::AudioEffectConfig;

    fn process_repeated(
        processor: &mut ReverbProcessor,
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

    fn render(config: ReverbConfig, frames: usize, parts: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let mut processor = ReverbProcessor::new(config);
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left = vec![0.0; frames];
        let mut right = vec![0.0; frames];
        left[0] = 1.0;
        right[0] = 1.0;
        process_repeated(&mut processor, &mut left, &mut right, parts);
        (left, right)
    }

    fn render_left_only(config: ReverbConfig, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut processor = ReverbProcessor::new(config);
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left = vec![0.0; frames];
        let mut right = vec![0.0; frames];
        left[0] = 1.0;
        process_repeated(&mut processor, &mut left, &mut right, &[2048]);
        (left, right)
    }

    #[test]
    fn mix_zero_is_exact_dry() {
        let config = ReverbConfig {
            mix_ratio: 0.0,
            ..Default::default()
        };
        let mut processor = ReverbProcessor::new(config);
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left: Vec<f32> = (0..4096).map(|n| (n as f32 * 0.021).sin()).collect();
        let mut right: Vec<f32> = (0..4096).map(|n| (n as f32 * 0.017).cos()).collect();
        let expected_left = left.clone();
        let expected_right = right.clone();
        process_repeated(&mut processor, &mut left, &mut right, &[2048]);
        assert_eq!(left, expected_left);
        assert_eq!(right, expected_right);
    }

    #[test]
    fn damping_reduces_late_impulse_energy() {
        let low_damping = ReverbConfig {
            damping: 0.0,
            mix_ratio: 1.0,
            ..Default::default()
        };
        let high_damping = ReverbConfig {
            damping: 1.0,
            mix_ratio: 1.0,
            ..Default::default()
        };
        let (low_left, low_right) = render(low_damping, 24_000, &[2048]);
        let (high_left, high_right) = render(high_damping, 24_000, &[2048]);
        let low_energy: f32 = low_left[8_000..]
            .iter()
            .chain(&low_right[8_000..])
            .map(|sample| sample * sample)
            .sum();
        let high_energy: f32 = high_left[8_000..]
            .iter()
            .chain(&high_right[8_000..])
            .map(|sample| sample * sample)
            .sum();
        assert!(high_energy < low_energy * 0.8);
    }

    #[test]
    fn width_zero_collapses_wet_channels_and_width_one_preserves_difference() {
        let width_zero = ReverbConfig {
            stereo_width: 0.0,
            mix_ratio: 1.0,
            ..Default::default()
        };
        let width_one = ReverbConfig {
            stereo_width: 1.0,
            mix_ratio: 1.0,
            ..Default::default()
        };
        let (zero_left, zero_right) = render_left_only(width_zero, 24_000);
        let (one_left, one_right) = render_left_only(width_one, 24_000);
        let zero_difference = zero_left[1_000..]
            .iter()
            .zip(&zero_right[1_000..])
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f32::max);
        let one_difference = one_left[1_000..]
            .iter()
            .zip(&one_right[1_000..])
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f32::max);
        assert!(zero_difference <= 1e-6);
        assert!(one_difference > 1e-4);
    }

    #[test]
    fn reset_repeats_the_same_impulse() {
        let mut processor = ReverbProcessor::new(ReverbConfig::default());
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut first_left = vec![0.0; 24_000];
        let mut first_right = vec![0.0; 24_000];
        first_left[0] = 1.0;
        first_right[0] = 1.0;
        process_repeated(
            &mut processor,
            &mut first_left,
            &mut first_right,
            &[1, 17, 511],
        );
        processor.reset();
        let mut second_left = vec![0.0; 24_000];
        let mut second_right = vec![0.0; 24_000];
        second_left[0] = 1.0;
        second_right[0] = 1.0;
        process_repeated(&mut processor, &mut second_left, &mut second_right, &[2048]);
        assert_eq!(first_left, second_left);
        assert_eq!(first_right, second_right);
    }

    #[test]
    fn output_stays_finite_for_non_finite_and_extreme_input() {
        let mut processor = ReverbProcessor::new(ReverbConfig::default());
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left = [f32::NAN, f32::INFINITY, f32::MAX, -f32::MAX];
        let mut right = [f32::NEG_INFINITY, 0.5, -f32::MAX, f32::MAX];
        processor.process(&mut left, &mut right);
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
    }

    #[test]
    fn legal_partitions_match_one_block() {
        let source_left: Vec<f32> = (0..24_000).map(|n| (n as f32 * 0.013).sin()).collect();
        let source_right: Vec<f32> = (0..24_000).map(|n| (n as f32 * 0.017).cos()).collect();
        let mut whole_left = source_left.clone();
        let mut whole_right = source_right.clone();
        let mut split_left = source_left;
        let mut split_right = source_right;
        let mut whole = ReverbProcessor::new(ReverbConfig::default());
        whole.prepare(ProcessSpec::internal()).unwrap();
        process_repeated(&mut whole, &mut whole_left, &mut whole_right, &[2048]);
        let mut split = ReverbProcessor::new(ReverbConfig::default());
        split.prepare(ProcessSpec::internal()).unwrap();
        process_repeated(
            &mut split,
            &mut split_left,
            &mut split_right,
            &[1, 17, 511, 2048],
        );
        for ((left_a, left_b), (right_a, right_b)) in whole_left
            .iter()
            .zip(&split_left)
            .zip(whole_right.iter().zip(&split_right))
        {
            assert!((left_a - left_b).abs() <= 1e-6);
            assert!((right_a - right_b).abs() <= 1e-6);
        }
    }

    #[test]
    fn room_size_controls_a_bounded_tail() {
        let mut small = ReverbProcessor::new(ReverbConfig {
            room_size: 0.0,
            ..Default::default()
        });
        let mut large = ReverbProcessor::new(ReverbConfig {
            room_size: 1.0,
            ..Default::default()
        });
        small.prepare(ProcessSpec::internal()).unwrap();
        large.prepare(ProcessSpec::internal()).unwrap();
        assert!(small.tail_frames() > 0);
        assert!(large.tail_frames() > small.tail_frames());
        assert!(large.tail_frames() <= 30 * 48_000);
    }

    #[test]
    fn config_updates_without_reprepare() {
        let mut processor = ReverbProcessor::new(ReverbConfig::default());
        processor.prepare(ProcessSpec::internal()).unwrap();
        processor
            .update_config(&AudioEffectConfig::Reverb(ReverbConfig {
                damping: 0.9,
                ..Default::default()
            }))
            .unwrap();
        assert!(processor.tail_frames() > 0);
    }
}
