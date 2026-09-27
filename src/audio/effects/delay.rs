use super::config::{AudioEffectConfig, DelayConfig};
use super::processor::{sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec};
use super::smoothing::EqualPowerTransition;

const SAMPLES_PER_MS: f32 = 48.0;
const SAMPLE_RATE_HZ: f32 = 48_000.0;
/// Two seconds at 48 kHz plus four samples so the four-point interpolator can
/// always read one neighbour on either side of the maximum delay.
const RING_CAPACITY: usize = 2_000 * 48 + 4;
/// Feedback is clamped here before it enters the recirculation loop so the
/// echo train can never diverge, independent of configuration validation.
const MAX_FEEDBACK: f32 = 0.9;
/// 20 ms equal-power crossfade between the normal and cross-feed routing
/// matrices, matching the compressor's mode-transition length.
const ROUTING_TRANSITION_FRAMES: usize = 960;
/// -80 dB residual: the echo train is considered finished once its peak decays
/// below this, giving the tail-length estimate.
const TAIL_DECAY_TARGET: f64 = 1.0e-4;

/// Fixed-capacity mono ring with four-point cubic Hermite fractional reads. The
/// buffer never resizes, and reads wrap without a modulo in the inner helper.
#[derive(Debug)]
struct FractionalDelayLine {
    buffer: Vec<f32>,
    write_index: usize,
}

impl FractionalDelayLine {
    fn new(capacity: usize) -> Self {
        Self {
            buffer: vec![0.0; capacity],
            write_index: 0,
        }
    }

    fn clear(&mut self) {
        for sample in &mut self.buffer {
            *sample = 0.0;
        }
        self.write_index = 0;
    }

    fn push(&mut self, sample: f32) {
        self.buffer[self.write_index] = sample;
        self.write_index += 1;
        if self.write_index == self.buffer.len() {
            self.write_index = 0;
        }
    }

    /// Interpolate the sample `delay` positions behind the write head. `delay`
    /// stays within `[0, capacity)` so a single conditional wrap suffices.
    fn read(&self, delay: f32) -> f32 {
        let capacity = self.buffer.len();
        let mut position = self.write_index as f32 - delay;
        if position < 0.0 {
            position += capacity as f32;
        }
        if position >= capacity as f32 {
            position -= capacity as f32;
        }
        let base = position.floor();
        let frac = position - base;
        let i1 = base as usize;
        let i0 = if i1 == 0 { capacity - 1 } else { i1 - 1 };
        let i2 = if i1 + 1 == capacity { 0 } else { i1 + 1 };
        let i3 = if i2 + 1 == capacity { 0 } else { i2 + 1 };
        hermite(
            frac,
            self.buffer[i0],
            self.buffer[i1],
            self.buffer[i2],
            self.buffer[i3],
        )
    }
}

/// Four-point (cubic) Catmull-Rom interpolation between `y1` and `y2`. Returns
/// `y1` exactly at `frac == 0.0`, so integer reads recover the stored sample.
fn hermite(frac: f32, y0: f32, y1: f32, y2: f32, y3: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

/// Constant-power dry/wet gains: `dry = cos(mix * pi/2)`, `wet = sin(mix * pi/2)`.
fn constant_power_gains(mix_ratio: f32) -> (f32, f32) {
    let angle = mix_ratio * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// One-pole low-pass `y = (1 - a) x + a y_prev` with `a = exp(-2*pi*cutoff/48k)`
/// and unity DC gain. One sits in each feedback path to damp the recirculating
/// echoes; because it spreads an impulse over time it also lowers each echo's
/// peak, so echoes decay faster than raw `feedback^n` (see the decay test note).
#[derive(Debug)]
struct OnePoleLowPass {
    state: f32,
    coefficient: f32,
}

impl OnePoleLowPass {
    fn new() -> Self {
        Self {
            state: 0.0,
            coefficient: 0.0,
        }
    }

    fn set_cutoff(&mut self, cutoff_hz: f32) {
        self.coefficient = (-2.0 * std::f32::consts::PI * cutoff_hz / SAMPLE_RATE_HZ).exp();
    }

    fn process(&mut self, input: f32) -> f32 {
        self.state = (1.0 - self.coefficient) * input + self.coefficient * self.state;
        if self.state.abs() < 1e-20 {
            self.state = 0.0;
        }
        self.state
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }
}

/// Stereo delay with independent left/right times, filtered feedback, and a
/// crossfaded normal/ping-pong routing matrix. Latency is zero; the audible
/// tail depends on feedback and the longer delay time.
#[derive(Debug)]
pub struct DelayProcessor {
    config: DelayConfig,
    prepared: bool,
    left_line: FractionalDelayLine,
    right_line: FractionalDelayLine,
    left_delay_samples: f32,
    right_delay_samples: f32,
    feedback: f32,
    left_feedback_filter: OnePoleLowPass,
    right_feedback_filter: OnePoleLowPass,
    routing: EqualPowerTransition,
    ping_pong: bool,
    dry_gain: f32,
    wet_gain: f32,
}

impl DelayProcessor {
    pub fn new(config: DelayConfig) -> Self {
        let (dry_gain, wet_gain) = constant_power_gains(config.mix_ratio);
        let mut left_feedback_filter = OnePoleLowPass::new();
        let mut right_feedback_filter = OnePoleLowPass::new();
        left_feedback_filter.set_cutoff(config.feedback_low_pass_hz);
        right_feedback_filter.set_cutoff(config.feedback_low_pass_hz);
        let mut routing = EqualPowerTransition::new(ROUTING_TRANSITION_FRAMES);
        routing.reset(config.ping_pong);
        Self {
            left_delay_samples: config.left_delay_ms * SAMPLES_PER_MS,
            right_delay_samples: config.right_delay_ms * SAMPLES_PER_MS,
            feedback: config.feedback.clamp(0.0, MAX_FEEDBACK),
            left_feedback_filter,
            right_feedback_filter,
            routing,
            ping_pong: config.ping_pong,
            dry_gain,
            wet_gain,
            config,
            prepared: false,
            left_line: FractionalDelayLine::new(RING_CAPACITY),
            right_line: FractionalDelayLine::new(RING_CAPACITY),
        }
    }

    /// True while the normal/ping-pong routing crossfade is in progress.
    pub fn routing_transition_active(&self) -> bool {
        self.routing.is_transitioning()
    }

    fn reset_state(&mut self) {
        self.left_line.clear();
        self.right_line.clear();
        self.left_feedback_filter.reset();
        self.right_feedback_filter.reset();
        self.routing.reset(self.ping_pong);
    }

    fn apply_config(&mut self, config: &DelayConfig) {
        self.left_delay_samples = config.left_delay_ms * SAMPLES_PER_MS;
        self.right_delay_samples = config.right_delay_ms * SAMPLES_PER_MS;
        self.feedback = config.feedback.clamp(0.0, MAX_FEEDBACK);
        self.left_feedback_filter.set_cutoff(config.feedback_low_pass_hz);
        self.right_feedback_filter.set_cutoff(config.feedback_low_pass_hz);
        if config.ping_pong != self.ping_pong {
            self.routing.start(self.ping_pong, config.ping_pong);
            self.ping_pong = config.ping_pong;
        }
        let (dry_gain, wet_gain) = constant_power_gains(config.mix_ratio);
        self.dry_gain = dry_gain;
        self.wet_gain = wet_gain;
        self.config = config.clone();
    }
}

impl AudioProcessor for DelayProcessor {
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
            left.len() <= ProcessSpec::internal().max_block_frames,
            "audio block exceeds prepared maximum"
        );
        debug_assert!(self.prepared);
        for (left, right) in left.iter_mut().zip(right.iter_mut()) {
            let input_left = sanitize_sample(*left);
            let input_right = sanitize_sample(*right);
            let delayed_left = self.left_line.read(self.left_delay_samples);
            let delayed_right = self.right_line.read(self.right_delay_samples);
            // Filter both feedback paths every sample so both stay warm across a
            // routing crossfade.
            let filtered_left = self.left_feedback_filter.process(delayed_left);
            let filtered_right = self.right_feedback_filter.process(delayed_right);
            let (normal_gain, cross_gain) = self.routing.next();
            let feedback_left = normal_gain * filtered_left + cross_gain * filtered_right;
            let feedback_right = normal_gain * filtered_right + cross_gain * filtered_left;
            self.left_line
                .push(input_left + self.feedback * feedback_left);
            self.right_line
                .push(input_right + self.feedback * feedback_right);
            *left = sanitize_sample(self.dry_gain * input_left + self.wet_gain * delayed_left);
            *right = sanitize_sample(self.dry_gain * input_right + self.wet_gain * delayed_right);
        }
    }

    fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
        let AudioEffectConfig::Delay(config) = config else {
            return Err(AudioProcessError::InvalidConfiguration(
                "delay requires delay configuration",
            ));
        };
        validate_config(config)?;
        self.apply_config(config);
        Ok(())
    }

    fn reset(&mut self) {
        self.reset_state();
    }

    fn latency_frames(&self) -> usize {
        0
    }

    fn tail_frames(&self) -> usize {
        let longer_delay_ms = self.config.left_delay_ms.max(self.config.right_delay_ms);
        let longer_delay_samples = (longer_delay_ms * SAMPLES_PER_MS).ceil() as usize;
        let feedback = self.config.feedback.clamp(0.0, MAX_FEEDBACK);
        if feedback <= 0.0 {
            // No recirculation: a single echo period is the whole tail.
            longer_delay_samples
        } else {
            // Repeats until the echo peak decays past -80 dB. Effect-local, with
            // no MAX_TAIL_FRAMES clamp; the chain applies the aggregate 30 s cap.
            let repeats = (TAIL_DECAY_TARGET.ln() / (feedback as f64).ln()).ceil() as usize;
            repeats * longer_delay_samples
        }
    }
}

fn validate_config(config: &DelayConfig) -> Result<(), AudioProcessError> {
    let valid = config.left_delay_ms.is_finite()
        && (1.0..=2_000.0).contains(&config.left_delay_ms)
        && config.right_delay_ms.is_finite()
        && (1.0..=2_000.0).contains(&config.right_delay_ms)
        && config.feedback.is_finite()
        && (0.0..=0.9).contains(&config.feedback)
        && config.feedback_low_pass_hz.is_finite()
        && (200.0..=20_000.0).contains(&config.feedback_low_pass_hz)
        && config.mix_ratio.is_finite()
        && (0.0..=1.0).contains(&config.mix_ratio);
    if valid {
        Ok(())
    } else {
        Err(AudioProcessError::InvalidConfiguration(
            "invalid delay configuration",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn process_repeated(
        processor: &mut DelayProcessor,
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

    fn render_impulse(config: DelayConfig, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut processor = DelayProcessor::new(config);
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left = vec![0.0_f32; frames];
        let mut right = vec![0.0_f32; frames];
        left[0] = 1.0;
        right[0] = 1.0;
        process_repeated(&mut processor, &mut left, &mut right, &[2_048]);
        (left, right)
    }

    fn first_wet_peak(samples: &[f32]) -> usize {
        samples
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, &sample)| sample.abs() > 1e-6)
            .map(|(index, _)| index)
            .expect("expected a wet peak after the dry impulse")
    }

    fn render_left_impulse(config: DelayConfig, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut processor = DelayProcessor::new(config);
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left = vec![0.0_f32; frames];
        let mut right = vec![0.0_f32; frames];
        left[0] = 1.0;
        process_repeated(&mut processor, &mut left, &mut right, &[2_048]);
        (left, right)
    }

    fn prepared_default() -> DelayProcessor {
        let mut delay = DelayProcessor::new(DelayConfig::default());
        delay.prepare(ProcessSpec::internal()).unwrap();
        delay
    }

    fn process_silence(processor: &mut DelayProcessor, frames: usize) {
        let mut left = vec![0.0_f32; frames];
        let mut right = vec![0.0_f32; frames];
        process_repeated(processor, &mut left, &mut right, &[2_048]);
    }

    /// Magnitude response of the feedback one-pole low-pass
    /// `y = (1 - a) x + a y_prev`, `a = exp(-2*pi*cutoff/48_000)`.
    fn one_pole_response(cutoff_hz: f32, frequency_hz: f32) -> f32 {
        let a = (-2.0 * std::f32::consts::PI * cutoff_hz / 48_000.0).exp();
        let omega = 2.0 * std::f32::consts::PI * frequency_hz / 48_000.0;
        (1.0 - a) / (1.0 - 2.0 * a * omega.cos() + a * a).sqrt()
    }

    #[test]
    fn feedback_echoes_follow_configured_decay_without_instability() {
        let config = DelayConfig {
            feedback: 0.9,
            mix_ratio: 1.0,
            ..Default::default()
        };
        let (left, _) = render_impulse(config, 12_000 * 8 + 1);
        // The first echo is the unfiltered wet copy of the impulse.
        assert!((left[12_000] - 1.0).abs() < 1e-3);
        // Deviation from the plan snippet (which expected peaks == 0.9^(k-1)
        // within 0.03): the 8 kHz feedback low-pass spreads each recirculated
        // echo over time, so its *peak* falls to ~0.649x per pass — measured
        // [1.0, 0.584, 0.341, 0.199, 0.116, 0.068]. A raw-ladder assertion is
        // physically impossible with the spec's filter. We instead pin the real
        // invariants: monotonic decay, boundedness by the feedback envelope
        // (the filter can only attenuate), and no instability.
        let mut previous = left[12_000];
        for repeat in 2..7i32 {
            let echo = left[12_000 * repeat as usize];
            assert!(echo > 0.0 && echo < previous);
            assert!(echo <= 0.9_f32.powi(repeat - 1) + 1e-3);
            previous = echo;
        }
        assert!(left.iter().all(|x| x.is_finite() && x.abs() <= 1.01));
    }

    #[test]
    fn ping_pong_echoes_alternate_channels() {
        let config = DelayConfig {
            ping_pong: true,
            left_delay_ms: 100.0,
            right_delay_ms: 100.0,
            feedback: 0.5,
            mix_ratio: 1.0,
            ..Default::default()
        };
        let (left, right) = render_left_impulse(config, 20_000);
        // A left-only impulse bounces L -> R -> L, each bounce quieter than the
        // last. Deviation from the plan snippet (R[9600] > 0.45, L[14400] > 0.2):
        // the 8 kHz feedback low-pass attenuates every crossing, so peaks land
        // below the raw ladder 1.0 / 0.5 / 0.25 — measured 1.0 / 0.325 / 0.105.
        // What this test actually pins is the alternation: each bounce lands on
        // the opposite channel and dominates it there, with a decaying envelope.
        assert!(left[4_800].abs() > 0.9 && left[4_800].abs() > right[4_800].abs());
        assert!(right[9_600].abs() > 0.25 && right[9_600].abs() > left[9_600].abs());
        assert!(left[14_400].abs() > 0.08 && left[14_400].abs() > right[14_400].abs());
        assert!(left[4_800].abs() > right[9_600].abs());
        assert!(right[9_600].abs() > left[14_400].abs());
    }

    #[test]
    fn feedback_low_pass_attenuates_12khz_relative_to_1khz() {
        let low = one_pole_response(8_000.0, 1_000.0);
        let high = one_pole_response(8_000.0, 12_000.0);
        assert!(high < low);
        assert!(low <= 1.0);
        assert!(high > 0.0);
    }

    #[test]
    fn routing_transition_finishes_after_exactly_960_frames() {
        let mut delay = prepared_default();
        delay
            .update_config(&AudioEffectConfig::Delay(DelayConfig {
                ping_pong: true,
                ..Default::default()
            }))
            .unwrap();
        assert!(delay.routing_transition_active());
        process_silence(&mut delay, 959);
        assert!(delay.routing_transition_active());
        process_silence(&mut delay, 1);
        assert!(!delay.routing_transition_active());
    }

    #[test]
    fn feedback_zero_reports_one_longer_delay() {
        let config = DelayConfig {
            feedback: 0.0,
            ..DelayConfig::default()
        };
        let mut delay = DelayProcessor::new(config);
        delay.prepare(ProcessSpec::internal()).unwrap();
        // Longer of 250 ms / 375 ms defaults = 375 ms * 48 = 18_000 frames.
        assert_eq!(delay.tail_frames(), 18_000);
    }

    #[test]
    fn feedback_point_nine_matches_minus_80db_repeat_formula() {
        let config = DelayConfig {
            feedback: 0.9,
            ..DelayConfig::default()
        };
        let mut delay = DelayProcessor::new(config);
        delay.prepare(ProcessSpec::internal()).unwrap();
        let repeats = (1e-4_f64.ln() / 0.9_f64.ln()).ceil() as usize;
        assert_eq!(delay.tail_frames(), repeats * 18_000);
    }

    #[test]
    fn integer_and_half_sample_impulses_are_positioned_correctly() {
        let mut line = FractionalDelayLine::new(96_004);
        line.push(1.0);
        for _ in 0..20 {
            line.push(0.0);
        }
        // Twenty-one pushes leave the impulse twenty-one samples behind the head.
        assert!((line.read(21.0) - 1.0).abs() < 1e-6);
        let half = line.read(21.5);
        assert!(half > 0.4 && half < 0.7);
    }

    #[test]
    fn default_left_and_right_echoes_use_distinct_times() {
        let (left, right) = render_impulse(DelayConfig::default(), 20_000);
        assert_eq!(first_wet_peak(&left), 12_000);
        assert_eq!(first_wet_peak(&right), 18_000);
    }

    #[test]
    fn mix_zero_is_exact_dry() {
        let config = DelayConfig {
            mix_ratio: 0.0,
            ..DelayConfig::default()
        };
        let input: Vec<f32> = (0..4_096).map(|n| (n as f32 * 0.021).sin() * 0.5).collect();
        let mut left = input.clone();
        let mut right = input.clone();
        let mut processor = DelayProcessor::new(config);
        processor.prepare(ProcessSpec::internal()).unwrap();
        process_repeated(&mut processor, &mut left, &mut right, &[2_048]);
        let expected: Vec<f32> = input.iter().map(|&s| sanitize_sample(s)).collect();
        assert_eq!(left, expected);
        assert_eq!(right, expected);
    }

    #[test]
    fn zero_feedback_produces_one_echo() {
        let config = DelayConfig {
            feedback: 0.0,
            left_delay_ms: 100.0,
            right_delay_ms: 100.0,
            mix_ratio: 1.0,
            ..DelayConfig::default()
        };
        let (left, _right) = render_impulse(config, 12_000);
        let echoes = left.iter().filter(|&&s| s.abs() > 1e-6).count();
        assert_eq!(echoes, 1);
    }

    #[test]
    fn maximum_delay_uses_frame_96000() {
        let config = DelayConfig {
            left_delay_ms: 2_000.0,
            right_delay_ms: 2_000.0,
            feedback: 0.0,
            mix_ratio: 1.0,
            ..DelayConfig::default()
        };
        let (left, _right) = render_impulse(config, 96_002);
        assert_eq!(first_wet_peak(&left), 96_000);
    }

    #[test]
    fn reset_repeats_the_same_impulse() {
        let mut processor = DelayProcessor::new(DelayConfig::default());
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut first_left = vec![0.0_f32; 20_000];
        let mut first_right = vec![0.0_f32; 20_000];
        first_left[0] = 1.0;
        first_right[0] = 1.0;
        process_repeated(&mut processor, &mut first_left, &mut first_right, &[2_048]);
        processor.reset();
        let mut second_left = vec![0.0_f32; 20_000];
        let mut second_right = vec![0.0_f32; 20_000];
        second_left[0] = 1.0;
        second_right[0] = 1.0;
        process_repeated(&mut processor, &mut second_left, &mut second_right, &[2_048]);
        assert_eq!(first_left, second_left);
        assert_eq!(first_right, second_right);
    }

    #[test]
    fn silence_denormals_and_non_finite_input_stay_finite() {
        let mut processor = DelayProcessor::new(DelayConfig::default());
        processor.prepare(ProcessSpec::internal()).unwrap();
        let mut left = vec![0.0, 1e-30, f32::NAN, f32::INFINITY, f32::MAX];
        let mut right = vec![0.0, -1e-30, f32::NEG_INFINITY, 0.5, -f32::MAX];
        processor.process(&mut left, &mut right);
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
    }

    #[test]
    fn legal_partitions_match_one_block_within_1e_6() {
        let source_left: Vec<f32> = (0..48_000).map(|n| (n as f32 * 0.013).sin() * 0.8).collect();
        let source_right: Vec<f32> = (0..48_000).map(|n| (n as f32 * 0.017).cos() * 0.6).collect();
        let mut whole_left = source_left.clone();
        let mut whole_right = source_right.clone();
        let mut split_left = source_left.clone();
        let mut split_right = source_right.clone();
        let mut whole = DelayProcessor::new(DelayConfig::default());
        whole.prepare(ProcessSpec::internal()).unwrap();
        process_repeated(&mut whole, &mut whole_left, &mut whole_right, &[2_048]);
        let mut split = DelayProcessor::new(DelayConfig::default());
        split.prepare(ProcessSpec::internal()).unwrap();
        process_repeated(&mut split, &mut split_left, &mut split_right, &[1, 17, 511, 2_048]);
        for ((a, b), (c, d)) in whole_left
            .iter()
            .zip(&split_left)
            .zip(whole_right.iter().zip(&split_right))
        {
            assert!((a - b).abs() <= 1e-6);
            assert!((c - d).abs() <= 1e-6);
        }
    }
}
