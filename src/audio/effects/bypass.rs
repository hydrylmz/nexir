use super::config::AudioEffectConfig;
use super::processor::{sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec};

const BYPASS_TRANSITION_MILLISECONDS: usize = 10;

#[derive(Clone, Copy, Debug)]
struct BypassTransition {
    total_frames: usize,
    current_frame: usize,
    start_angle: f32,
    end_angle: f32,
    current_angle: f32,
}

impl BypassTransition {
    fn new(total_frames: usize, enabled: bool) -> Self {
        let angle = enabled_angle(enabled);
        Self {
            total_frames,
            current_frame: total_frames,
            start_angle: angle,
            end_angle: angle,
            current_angle: angle,
        }
    }

    fn start(&mut self, enabled: bool) {
        let target = enabled_angle(enabled);
        self.start_angle = self.current_angle;
        self.end_angle = target;
        self.current_frame = if self.current_angle == target {
            self.total_frames
        } else {
            0
        };
    }

    fn next(&mut self) -> (f32, f32) {
        if !self.is_transitioning() {
            self.current_angle = self.end_angle;
            return angle_gains(self.end_angle);
        }

        if self.current_frame + 1 >= self.total_frames {
            self.current_angle = self.end_angle;
        } else {
            let progress = self.current_frame as f32 / (self.total_frames - 1) as f32;
            self.current_angle = self.start_angle + (self.end_angle - self.start_angle) * progress;
        }
        self.current_frame += 1;
        angle_gains(self.current_angle)
    }

    fn reset(&mut self, enabled: bool) {
        let angle = enabled_angle(enabled);
        self.start_angle = angle;
        self.end_angle = angle;
        self.current_angle = angle;
        self.current_frame = self.total_frames;
    }

    fn is_transitioning(&self) -> bool {
        self.current_frame < self.total_frames
    }
}

fn enabled_angle(enabled: bool) -> f32 {
    if enabled {
        std::f32::consts::FRAC_PI_2
    } else {
        0.0
    }
}

fn angle_gains(angle: f32) -> (f32, f32) {
    if angle == 0.0 {
        (1.0, 0.0)
    } else if angle == std::f32::consts::FRAC_PI_2 {
        (0.0, 1.0)
    } else {
        (angle.cos(), angle.sin())
    }
}

pub struct BypassedProcessor {
    processor: Box<dyn AudioProcessor>,
    spec: ProcessSpec,
    dry_left: Vec<f32>,
    dry_right: Vec<f32>,
    dry_write_index: usize,
    enabled: bool,
    initial_enabled: bool,
    transition: BypassTransition,
}

impl BypassedProcessor {
    pub fn prepare(
        mut processor: Box<dyn AudioProcessor>,
        spec: ProcessSpec,
        enabled: bool,
    ) -> Result<Self, AudioProcessError> {
        spec.validate()?;
        processor.prepare(spec)?;
        let ring_len = processor
            .latency_frames()
            .checked_add(spec.max_block_frames)
            .ok_or(AudioProcessError::InvalidConfiguration(
                "bypass dry delay size overflow",
            ))?;
        let transition_frames = spec.sample_rate as usize * BYPASS_TRANSITION_MILLISECONDS / 1_000;
        let transition = BypassTransition::new(transition_frames, enabled);
        Ok(Self {
            processor,
            spec,
            dry_left: vec![0.0; ring_len],
            dry_right: vec![0.0; ring_len],
            dry_write_index: 0,
            enabled,
            initial_enabled: enabled,
            transition,
        })
    }

    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        assert_eq!(left.len(), right.len(), "stereo channel lengths must match");
        assert!(
            (1..=self.spec.max_block_frames).contains(&left.len()),
            "audio block length is outside the prepared range"
        );

        let latency = self.processor.latency_frames();
        for frame in 0..left.len() {
            let dry_left = sanitize_sample(left[frame]);
            let dry_right = sanitize_sample(right[frame]);
            self.dry_left[self.dry_write_index] = dry_left;
            self.dry_right[self.dry_write_index] = dry_right;
            left[frame] = dry_left;
            right[frame] = dry_right;
            self.dry_write_index += 1;
            if self.dry_write_index == self.dry_left.len() {
                self.dry_write_index = 0;
            }
        }

        self.processor.process(left, right);

        let ring_len = self.dry_left.len();
        let block_start = (self.dry_write_index + ring_len - left.len()) % ring_len;
        for frame in 0..left.len() {
            let write_index = (block_start + frame) % ring_len;
            let read_index = (write_index + ring_len - latency) % ring_len;
            let dry_left = self.dry_left[read_index];
            let dry_right = self.dry_right[read_index];
            let wet_left = sanitize_sample(left[frame]);
            let wet_right = sanitize_sample(right[frame]);
            let (dry_gain, wet_gain) = self.transition.next();
            left[frame] = sanitize_sample(dry_left * dry_gain + wet_left * wet_gain);
            right[frame] = sanitize_sample(dry_right * dry_gain + wet_right * wet_gain);
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if enabled != self.enabled {
            self.enabled = enabled;
            self.transition.start(enabled);
        }
    }

    pub fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
        self.processor.update_config(config)
    }

    pub fn reset(&mut self) {
        self.processor.reset();
        self.dry_left.fill(0.0);
        self.dry_right.fill(0.0);
        self.dry_write_index = 0;
        self.transition.reset(self.enabled);
    }

    pub fn latency_frames(&self) -> usize {
        self.processor.latency_frames()
    }

    pub fn tail_frames(&self) -> usize {
        if self.initial_enabled || self.enabled || self.transition.is_transitioning() {
            self.processor.tail_frames()
        } else {
            0
        }
    }

    pub fn is_transitioning(&self) -> bool {
        self.transition.is_transitioning()
    }

    pub fn is_fully_dry(&self) -> bool {
        !self.enabled && !self.transition.is_transitioning()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::effects::{AudioEffectConfig, CompressorConfig};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct TestDelayProcessor {
        delay_frames: usize,
        left_ring: Vec<f32>,
        right_ring: Vec<f32>,
        write_index: usize,
        processed_frames: usize,
        entries: Arc<AtomicUsize>,
        tail_frames: usize,
        reject_updates: bool,
    }

    impl TestDelayProcessor {
        fn new(delay_frames: usize) -> Self {
            Self::with_entries(delay_frames, Arc::new(AtomicUsize::new(0)))
        }

        fn with_entries(delay_frames: usize, entries: Arc<AtomicUsize>) -> Self {
            Self {
                delay_frames,
                left_ring: Vec::new(),
                right_ring: Vec::new(),
                write_index: 0,
                processed_frames: 0,
                entries,
                tail_frames: 31,
                reject_updates: false,
            }
        }
    }

    impl AudioProcessor for TestDelayProcessor {
        fn prepare(&mut self, _spec: ProcessSpec) -> Result<(), AudioProcessError> {
            let len = self.delay_frames.max(1);
            self.left_ring = vec![0.0; len];
            self.right_ring = vec![0.0; len];
            self.reset();
            Ok(())
        }

        fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
            self.entries.fetch_add(1, Ordering::Relaxed);
            for frame in 0..left.len() {
                let input_left = left[frame];
                let input_right = right[frame];
                if self.delay_frames == 0 {
                    left[frame] = input_left;
                    right[frame] = input_right;
                } else {
                    left[frame] = self.left_ring[self.write_index];
                    right[frame] = self.right_ring[self.write_index];
                    self.left_ring[self.write_index] = input_left;
                    self.right_ring[self.write_index] = input_right;
                    self.write_index = (self.write_index + 1) % self.delay_frames;
                }
                self.processed_frames += 1;
            }
        }

        fn update_config(&mut self, _config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
            if self.reject_updates {
                Err(AudioProcessError::InvalidConfiguration("test rejection"))
            } else {
                Ok(())
            }
        }

        fn reset(&mut self) {
            self.left_ring.fill(0.0);
            self.right_ring.fill(0.0);
            self.write_index = 0;
            self.processed_frames = 0;
        }

        fn latency_frames(&self) -> usize {
            self.delay_frames
        }

        fn tail_frames(&self) -> usize {
            self.tail_frames
        }
    }

    struct TestWetProcessor {
        output: f32,
    }

    impl AudioProcessor for TestWetProcessor {
        fn prepare(&mut self, _spec: ProcessSpec) -> Result<(), AudioProcessError> {
            Ok(())
        }

        fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
            left.fill(self.output);
            right.fill(self.output);
        }

        fn update_config(&mut self, _config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
            Ok(())
        }

        fn reset(&mut self) {}

        fn latency_frames(&self) -> usize {
            0
        }

        fn tail_frames(&self) -> usize {
            0
        }
    }

    fn render_impulse_peak(processor: &mut BypassedProcessor, frames: usize) -> usize {
        let mut left = vec![0.0; frames];
        let mut right = vec![0.0; frames];
        left[0] = 1.0;
        right[0] = 1.0;
        processor.process(&mut left, &mut right);
        left.iter()
            .position(|sample| sample.abs() > 1e-6)
            .expect("impulse should be emitted")
    }

    #[test]
    fn fully_wet_and_dry_endpoints_are_exact_for_large_inputs() {
        let spec = ProcessSpec::internal();
        let mut wet = BypassedProcessor::prepare(
            Box::new(TestWetProcessor { output: 1.0 }),
            spec,
            true,
        )
        .unwrap();
        let mut wet_left = [f32::MAX];
        let mut wet_right = [-f32::MAX];
        wet.process(&mut wet_left, &mut wet_right);
        assert_eq!(wet_left, [1.0]);
        assert_eq!(wet_right, [1.0]);

        let mut dry = BypassedProcessor::prepare(
            Box::new(TestWetProcessor { output: 1.0 }),
            spec,
            false,
        )
        .unwrap();
        let mut dry_left = [f32::MAX];
        let mut dry_right = [-f32::MAX];
        dry.process(&mut dry_left, &mut dry_right);
        assert_eq!(dry_left, [f32::MAX]);
        assert_eq!(dry_right, [-f32::MAX]);
    }

    #[test]
    fn coalesced_enable_then_disable_does_not_leak_wet_output() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestWetProcessor { output: 1.0 }),
            ProcessSpec::internal(),
            false,
        )
        .unwrap();
        wrapped.set_enabled(true);
        wrapped.set_enabled(false);

        let mut left = [0.0];
        let mut right = [0.0];
        wrapped.process(&mut left, &mut right);

        assert_eq!(left, [0.0]);
        assert_eq!(right, [0.0]);
        assert!(wrapped.is_fully_dry());
    }

    #[test]
    fn reversing_transition_starts_from_current_mix() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestWetProcessor { output: 0.0 }),
            ProcessSpec::internal(),
            false,
        )
        .unwrap();
        wrapped.set_enabled(true);

        let mut left = vec![1.0; 240];
        let mut right = vec![1.0; 240];
        wrapped.process(&mut left, &mut right);
        let before_reversal = left[239];

        wrapped.set_enabled(false);
        let mut left = [1.0];
        let mut right = [1.0];
        wrapped.process(&mut left, &mut right);

        assert!((left[0] - before_reversal).abs() <= 1e-6);
        assert!((right[0] - before_reversal).abs() <= 1e-6);
    }

    #[test]
    fn wet_and_bypassed_impulses_have_the_same_latency() {
        let spec = ProcessSpec::internal();
        let mut wrapped =
            BypassedProcessor::prepare(Box::new(TestDelayProcessor::new(7)), spec, true).unwrap();
        let wet_peak = render_impulse_peak(&mut wrapped, 32);
        wrapped.reset();
        wrapped.set_enabled(false);
        let mut silence_left = vec![0.0; 480];
        let mut silence_right = vec![0.0; 480];
        wrapped.process(&mut silence_left, &mut silence_right);
        wrapped.reset();
        let dry_peak = render_impulse_peak(&mut wrapped, 32);
        assert_eq!(wet_peak, 7);
        assert_eq!(dry_peak, wet_peak);
    }

    #[test]
    fn bypass_transition_finishes_after_exactly_480_frames() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(0)),
            ProcessSpec::internal(),
            true,
        )
        .unwrap();
        wrapped.set_enabled(false);
        let mut left = vec![0.0; 479];
        let mut right = vec![0.0; 479];
        wrapped.process(&mut left, &mut right);
        assert!(wrapped.is_transitioning());
        let mut left = [0.0];
        let mut right = [0.0];
        wrapped.process(&mut left, &mut right);
        assert!(wrapped.is_fully_dry());
    }

    #[test]
    fn wrapped_processor_advances_while_bypassed() {
        let entries = Arc::new(AtomicUsize::new(0));
        let processor = TestDelayProcessor::with_entries(3, Arc::clone(&entries));
        let mut wrapped =
            BypassedProcessor::prepare(Box::new(processor), ProcessSpec::internal(), false)
                .unwrap();
        let mut left = vec![0.0; 16];
        let mut right = vec![0.0; 16];
        wrapped.process(&mut left, &mut right);
        assert_eq!(entries.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn reset_clears_the_dry_delay() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(7)),
            ProcessSpec::internal(),
            false,
        )
        .unwrap();
        let mut left = [1.0];
        let mut right = [1.0];
        wrapped.process(&mut left, &mut right);
        wrapped.reset();
        let mut left = vec![0.0; 8];
        let mut right = vec![0.0; 8];
        wrapped.process(&mut left, &mut right);
        assert!(left.iter().all(|sample| *sample == 0.0));
        assert!(right.iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn legal_minimum_and_maximum_blocks_process() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(1)),
            ProcessSpec::internal(),
            true,
        )
        .unwrap();
        let mut one_left = [0.0];
        let mut one_right = [0.0];
        wrapped.process(&mut one_left, &mut one_right);
        let mut max_left = vec![0.0; 2_048];
        let mut max_right = vec![0.0; 2_048];
        wrapped.process(&mut max_left, &mut max_right);
    }

    #[test]
    #[should_panic(expected = "stereo channel lengths must match")]
    fn mismatched_channel_lengths_panic_before_processor_entry() {
        let entries = Arc::new(AtomicUsize::new(0));
        let processor = TestDelayProcessor::with_entries(0, Arc::clone(&entries));
        let mut wrapped =
            BypassedProcessor::prepare(Box::new(processor), ProcessSpec::internal(), true).unwrap();
        let mut left = [0.0];
        let mut right = [0.0, 0.0];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wrapped.process(&mut left, &mut right);
        }));
        assert!(result.is_err());
        assert_eq!(entries.load(Ordering::Relaxed), 0);
        std::panic::resume_unwind(result.unwrap_err());
    }

    #[test]
    fn disabled_at_render_start_has_no_tail_but_keeps_latency() {
        let disabled = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(7)),
            ProcessSpec::internal(),
            false,
        )
        .unwrap();
        assert_eq!(disabled.latency_frames(), 7);
        assert_eq!(disabled.tail_frames(), 0);
        let enabled = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(7)),
            ProcessSpec::internal(),
            true,
        )
        .unwrap();
        assert_eq!(enabled.tail_frames(), 31);
    }

    #[test]
    fn update_config_delegates_errors() {
        let mut processor = TestDelayProcessor::new(0);
        processor.reject_updates = true;
        let mut wrapped =
            BypassedProcessor::prepare(Box::new(processor), ProcessSpec::internal(), true).unwrap();
        assert!(matches!(
            wrapped.update_config(&AudioEffectConfig::Compressor(CompressorConfig::default())),
            Err(AudioProcessError::InvalidConfiguration("test rejection"))
        ));
    }

    #[test]
    fn non_finite_input_produces_finite_aligned_output() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(2)),
            ProcessSpec::internal(),
            false,
        )
        .unwrap();
        let mut left = [f32::NAN, f32::INFINITY, 0.0];
        let mut right = [f32::NEG_INFINITY, f32::NAN, 0.0];
        wrapped.process(&mut left, &mut right);
        assert!(left.iter().all(|sample| sample.is_finite()));
        assert!(right.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn repeated_enable_state_is_a_no_op_and_reset_keeps_it() {
        let mut wrapped = BypassedProcessor::prepare(
            Box::new(TestDelayProcessor::new(0)),
            ProcessSpec::internal(),
            false,
        )
        .unwrap();
        wrapped.set_enabled(false);
        assert!(wrapped.is_fully_dry());
        wrapped.set_enabled(true);
        assert!(wrapped.is_transitioning());
        wrapped.set_enabled(true);
        wrapped.reset();
        assert!(!wrapped.is_transitioning());
        assert!(!wrapped.is_fully_dry());
    }
}
