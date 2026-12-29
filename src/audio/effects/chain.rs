use super::bypass::BypassedProcessor;
use super::compressor::CompressorProcessor;
use super::config::{AudioEffectChainConfig, AudioEffectConfig, AudioEffectId};
use super::delay::DelayProcessor;
use super::noise_reduction::NoiseReductionProcessor;
use super::processor::{
    sanitize_sample, AudioProcessError, AudioProcessor, ProcessSpec, MAX_TAIL_FRAMES,
};
use super::reverb::ReverbProcessor;
use super::true_peak_limiter::TruePeakLimiterProcessor;
use crate::audio::audio_mixer::soft_limiter;

struct ChainSlot {
    id: AudioEffectId,
    config: AudioEffectConfig,
    processor: BypassedProcessor,
    enabled: bool,
    transition_frames_remaining: usize,
}

pub struct AudioEffectChain {
    spec: ProcessSpec,
    slots: Vec<ChainSlot>,
    latency_frames: usize,
}

impl AudioEffectChain {
    pub fn prepare(
        config: &AudioEffectChainConfig,
        spec: ProcessSpec,
    ) -> Result<Self, AudioProcessError> {
        spec.validate()?;
        config
            .validate()
            .map_err(|_| AudioProcessError::InvalidConfiguration("invalid effect chain"))?;
        let mut slots = Vec::with_capacity(config.slots.len());
        let mut latency_frames = 0usize;
        for slot in &config.slots {
            let processor = processor_for_config(&slot.effect)?;
            let processor = BypassedProcessor::prepare(processor, spec, slot.enabled)?;
            latency_frames = latency_frames
                .checked_add(processor.latency_frames())
                .ok_or(AudioProcessError::InvalidConfiguration(
                    "effect chain latency overflow",
                ))?;
            slots.push(ChainSlot {
                id: slot.id,
                config: slot.effect.clone(),
                processor,
                enabled: slot.enabled,
                transition_frames_remaining: 0,
            });
        }
        Ok(Self {
            spec,
            slots,
            latency_frames,
        })
    }

    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        assert_eq!(left.len(), right.len(), "stereo channel lengths must match");
        assert!(
            (1..=self.spec.max_block_frames).contains(&left.len()),
            "audio block length is outside the prepared range"
        );
        for slot in &mut self.slots {
            slot.processor.process(left, right);
            slot.transition_frames_remaining =
                slot.transition_frames_remaining.saturating_sub(left.len());
        }
    }

    pub fn update_slot(
        &mut self,
        id: AudioEffectId,
        config: &AudioEffectConfig,
    ) -> Result<(), AudioProcessError> {
        let slot = self.slot_mut(id)?;
        if !same_effect_variant(&slot.config, config) {
            return Err(AudioProcessError::InvalidConfiguration(
                "effect configuration variant does not match prepared slot",
            ));
        }
        slot.processor.update_config(config)?;
        slot.config = config.clone();
        Ok(())
    }

    pub fn set_enabled(
        &mut self,
        id: AudioEffectId,
        enabled: bool,
    ) -> Result<(), AudioProcessError> {
        let transition_frames = self.spec.sample_rate as usize / 100;
        let slot = self.slot_mut(id)?;
        if slot.enabled != enabled {
            slot.enabled = enabled;
            slot.transition_frames_remaining = transition_frames;
            slot.processor.set_enabled(enabled);
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.processor.reset();
            slot.transition_frames_remaining = 0;
        }
    }

    pub fn latency_frames(&self) -> usize {
        self.latency_frames
    }

    pub fn tail_frames(&self) -> usize {
        self.slots
            .iter()
            .fold(0usize, |tail, slot| {
                let audible_tail = if slot.enabled || slot.transition_frames_remaining > 0 {
                    slot.processor.tail_frames()
                } else {
                    0
                };
                tail.saturating_add(audible_tail)
            })
            .min(MAX_TAIL_FRAMES)
    }

    fn slot_mut(&mut self, id: AudioEffectId) -> Result<&mut ChainSlot, AudioProcessError> {
        self.slots.iter_mut().find(|slot| slot.id == id).ok_or(
            AudioProcessError::InvalidConfiguration("audio effect slot id was not found"),
        )
    }
}

fn same_effect_variant(left: &AudioEffectConfig, right: &AudioEffectConfig) -> bool {
    std::mem::discriminant(left) == std::mem::discriminant(right)
}

fn processor_for_config(
    config: &AudioEffectConfig,
) -> Result<Box<dyn AudioProcessor>, AudioProcessError> {
    match config {
        AudioEffectConfig::LegacySoftLimiter => Ok(Box::new(LegacySoftLimiterProcessor)),
        AudioEffectConfig::Compressor(config) => {
            Ok(Box::new(CompressorProcessor::new(config.clone())))
        }
        AudioEffectConfig::TruePeakLimiter(config) => {
            Ok(Box::new(TruePeakLimiterProcessor::new(config.clone())))
        }
        AudioEffectConfig::NoiseReduction(config) => {
            Ok(Box::new(NoiseReductionProcessor::new(config.clone())))
        }
        AudioEffectConfig::Reverb(config) => Ok(Box::new(ReverbProcessor::new(config.clone()))),
        AudioEffectConfig::Delay(config) => Ok(Box::new(DelayProcessor::new(config.clone()))),
    }
}

struct LegacySoftLimiterProcessor;

impl AudioProcessor for LegacySoftLimiterProcessor {
    fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
        spec.validate()
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        for sample in left.iter_mut().chain(right.iter_mut()) {
            *sample = soft_limiter(sanitize_sample(*sample));
        }
    }

    fn update_config(&mut self, config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
        match config {
            AudioEffectConfig::LegacySoftLimiter => Ok(()),
            _ => Err(AudioProcessError::InvalidConfiguration(
                "legacy limiter requires legacy limiter configuration",
            )),
        }
    }

    fn reset(&mut self) {}

    fn latency_frames(&self) -> usize {
        0
    }

    fn tail_frames(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::effects::{
        AudioEffectKind, AudioEffectSlot, CompressorConfig, DelayConfig, NoiseReductionConfig,
        ReverbConfig, TruePeakLimiterConfig,
    };
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingAllocator;

    thread_local! {
        static COUNT_PROCESS_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
        static PROCESS_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            COUNT_PROCESS_ALLOCATIONS.with(|enabled| {
                if enabled.get() {
                    PROCESS_ALLOCATIONS.with(|count| count.set(count.get() + 1));
                }
            });
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            System.dealloc(pointer, layout);
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    struct TestProcessor {
        latency: usize,
        tail: usize,
        gain: f32,
        offset: f32,
        resets: Arc<AtomicUsize>,
        entries: Arc<AtomicUsize>,
    }

    impl TestProcessor {
        fn new(latency: usize, tail: usize, gain: f32, offset: f32) -> Self {
            Self {
                latency,
                tail,
                gain,
                offset,
                resets: Arc::new(AtomicUsize::new(0)),
                entries: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl AudioProcessor for TestProcessor {
        fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
            spec.validate()
        }

        fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
            self.entries.fetch_add(1, Ordering::Relaxed);
            for sample in left.iter_mut().chain(right.iter_mut()) {
                *sample = *sample * self.gain + self.offset;
            }
        }

        fn update_config(&mut self, _config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
            Ok(())
        }

        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::Relaxed);
        }

        fn latency_frames(&self) -> usize {
            self.latency
        }

        fn tail_frames(&self) -> usize {
            self.tail
        }
    }

    struct TestDelayProcessor {
        delay_frames: usize,
        left_ring: Vec<f32>,
        right_ring: Vec<f32>,
        write_index: usize,
    }

    impl TestDelayProcessor {
        fn new(delay_frames: usize) -> Self {
            Self {
                delay_frames,
                left_ring: Vec::new(),
                right_ring: Vec::new(),
                write_index: 0,
            }
        }
    }

    impl AudioProcessor for TestDelayProcessor {
        fn prepare(&mut self, spec: ProcessSpec) -> Result<(), AudioProcessError> {
            spec.validate()?;
            let ring_len = self.delay_frames.max(1);
            self.left_ring = vec![0.0; ring_len];
            self.right_ring = vec![0.0; ring_len];
            self.reset();
            Ok(())
        }

        fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
            for frame in 0..left.len() {
                if self.delay_frames == 0 {
                    continue;
                }
                let input_left = left[frame];
                let input_right = right[frame];
                left[frame] = self.left_ring[self.write_index];
                right[frame] = self.right_ring[self.write_index];
                self.left_ring[self.write_index] = input_left;
                self.right_ring[self.write_index] = input_right;
                self.write_index = (self.write_index + 1) % self.delay_frames;
            }
        }

        fn update_config(&mut self, _config: &AudioEffectConfig) -> Result<(), AudioProcessError> {
            Ok(())
        }

        fn reset(&mut self) {
            self.left_ring.fill(0.0);
            self.right_ring.fill(0.0);
            self.write_index = 0;
        }

        fn latency_frames(&self) -> usize {
            self.delay_frames
        }

        fn tail_frames(&self) -> usize {
            0
        }
    }

    fn test_chain(processors: Vec<(AudioEffectId, TestProcessor, bool)>) -> AudioEffectChain {
        let spec = ProcessSpec::internal();
        let mut slots = Vec::new();
        let mut latency_frames = 0;
        for (id, processor, enabled) in processors {
            latency_frames += processor.latency;
            slots.push(ChainSlot {
                id,
                config: AudioEffectConfig::LegacySoftLimiter,
                processor: BypassedProcessor::prepare(Box::new(processor), spec, enabled).unwrap(),
                enabled,
                transition_frames_remaining: 0,
            });
        }
        AudioEffectChain {
            spec,
            slots,
            latency_frames,
        }
    }

    fn test_chain_with_latencies(latencies: &[usize]) -> AudioEffectChain {
        let spec = ProcessSpec::internal();
        let mut slots = Vec::new();
        let mut latency_frames = 0;
        for (index, latency) in latencies.iter().copied().enumerate() {
            let processor = TestDelayProcessor::new(latency);
            latency_frames += latency;
            slots.push(ChainSlot {
                id: AudioEffectId(index as u64),
                config: AudioEffectConfig::LegacySoftLimiter,
                processor: BypassedProcessor::prepare(Box::new(processor), spec, true).unwrap(),
                enabled: true,
                transition_frames_remaining: 0,
            });
        }
        AudioEffectChain {
            spec,
            slots,
            latency_frames,
        }
    }

    #[test]
    fn legacy_processor_matches_existing_sample_function() {
        let config = AudioEffectChainConfig::legacy_default_master();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        let mut left = vec![
            -f32::MAX,
            -1.0e30,
            -2.0,
            -0.8,
            0.0,
            0.8,
            2.0,
            1.0e30,
            f32::MAX,
        ];
        let mut right = left.clone();
        let expected = left
            .iter()
            .copied()
            .map(|sample| soft_limiter(sanitize_sample(sample)))
            .collect::<Vec<_>>();
        chain.process(&mut left, &mut right);
        assert_eq!(left, expected);
        assert_eq!(right, expected);
    }

    #[test]
    fn legacy_bypass_transition_mixes_actual_limiter_output() {
        let config = AudioEffectChainConfig::legacy_default_master();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        chain.set_enabled(AudioEffectId(0), false).unwrap();
        let mut left = vec![2.0; 241];
        let mut right = left.clone();
        chain.process(&mut left, &mut right);

        let angle = std::f32::consts::FRAC_PI_2 * (1.0 - 240.0 / 479.0);
        let expected = 2.0 * angle.cos() + soft_limiter(2.0) * angle.sin();
        assert!((left[240] - expected).abs() <= 1.0e-6);
        assert!((right[240] - expected).abs() <= 1.0e-6);
    }

    #[test]
    fn chain_reports_summed_serial_latency() {
        let mut chain = test_chain_with_latencies(&[3, 5, 11]);
        assert_eq!(chain.latency_frames(), 19);
        let mut left = vec![0.0; 32];
        let mut right = vec![0.0; 32];
        left[0] = 1.0;
        right[0] = 1.0;
        chain.process(&mut left, &mut right);
        assert_eq!(
            left.iter().position(|sample| sample.abs() > 1.0e-6),
            Some(19)
        );
        assert_eq!(
            right.iter().position(|sample| sample.abs() > 1.0e-6),
            Some(19)
        );
    }

    #[test]
    fn missing_slot_updates_return_unknown_id() {
        let mut chain = AudioEffectChain::prepare(
            &AudioEffectChainConfig::legacy_default_master(),
            ProcessSpec::internal(),
        )
        .unwrap();
        let missing = AudioEffectId(99);
        assert!(matches!(
            chain.update_slot(missing, &AudioEffectConfig::LegacySoftLimiter),
            Err(AudioProcessError::InvalidConfiguration(_))
        ));
        assert!(chain.set_enabled(missing, false).is_err());
    }

    #[test]
    fn wrong_config_variant_is_rejected_without_mutating_slot() {
        let mut chain = AudioEffectChain::prepare(
            &AudioEffectChainConfig::legacy_default_master(),
            ProcessSpec::internal(),
        )
        .unwrap();
        assert!(chain
            .update_slot(
                AudioEffectId(0),
                &AudioEffectConfig::Compressor(CompressorConfig::default()),
            )
            .is_err());
        let mut left = [2.0];
        let mut right = [2.0];
        chain.process(&mut left, &mut right);
        assert_eq!(left[0], soft_limiter(2.0));
    }

    #[test]
    fn processors_run_in_serial_slot_order() {
        let mut chain = test_chain(vec![
            (AudioEffectId(0), TestProcessor::new(0, 0, 2.0, 0.0), true),
            (AudioEffectId(1), TestProcessor::new(0, 0, 1.0, 1.0), true),
        ]);
        let mut left = [2.0];
        let mut right = [2.0];
        chain.process(&mut left, &mut right);
        assert_eq!(left, [5.0]);
        assert_eq!(right, [5.0]);
    }

    #[test]
    fn reset_reaches_every_processor() {
        let first = TestProcessor::new(0, 0, 1.0, 0.0);
        let second = TestProcessor::new(0, 0, 1.0, 0.0);
        let first_resets = Arc::clone(&first.resets);
        let second_resets = Arc::clone(&second.resets);
        let mut chain = test_chain(vec![
            (AudioEffectId(0), first, true),
            (AudioEffectId(1), second, true),
        ]);
        let before_first = first_resets.load(Ordering::Relaxed);
        let before_second = second_resets.load(Ordering::Relaxed);
        chain.reset();
        assert_eq!(first_resets.load(Ordering::Relaxed), before_first + 1);
        assert_eq!(second_resets.load(Ordering::Relaxed), before_second + 1);
    }

    #[test]
    fn disabled_slots_contribute_no_tail_after_bypass_finishes() {
        let mut chain = test_chain(vec![(
            AudioEffectId(0),
            TestProcessor::new(0, 73, 1.0, 0.0),
            true,
        )]);
        assert_eq!(chain.tail_frames(), 73);
        chain.set_enabled(AudioEffectId(0), false).unwrap();
        let mut left = vec![0.0; 480];
        let mut right = vec![0.0; 480];
        chain.process(&mut left, &mut right);
        assert_eq!(chain.tail_frames(), 0);
    }

    #[test]
    fn aggregate_tail_is_capped_at_1440000_frames() {
        let chain = test_chain(vec![
            (
                AudioEffectId(0),
                TestProcessor::new(0, usize::MAX, 1.0, 0.0),
                true,
            ),
            (
                AudioEffectId(1),
                TestProcessor::new(0, usize::MAX, 1.0, 0.0),
                true,
            ),
        ]);
        assert_eq!(chain.tail_frames(), 1_440_000);
    }

    #[test]
    fn empty_chain_passes_audio_through_and_has_no_timing() {
        let mut chain =
            AudioEffectChain::prepare(&AudioEffectChainConfig::default(), ProcessSpec::internal())
                .unwrap();
        let mut left = [0.25];
        let mut right = [-0.5];
        chain.process(&mut left, &mut right);
        assert_eq!(left, [0.25]);
        assert_eq!(right, [-0.5]);
        assert_eq!(chain.latency_frames(), 0);
        assert_eq!(chain.tail_frames(), 0);
    }

    #[test]
    fn registered_noise_reduction_has_fixed_latency_and_duplicate_ids_are_rejected() {
        let mut noise_reduction = AudioEffectChainConfig::default();
        noise_reduction.slots.push(AudioEffectSlot {
            id: AudioEffectId(0),
            enabled: true,
            effect: AudioEffectConfig::NoiseReduction(NoiseReductionConfig::default()),
        });
        let chain = AudioEffectChain::prepare(&noise_reduction, ProcessSpec::internal()).unwrap();
        assert_eq!(chain.latency_frames(), 768);
        let mut duplicate = AudioEffectChainConfig::legacy_default_master();
        duplicate.slots.push(duplicate.slots[0].clone());
        assert!(matches!(
            AudioEffectChain::prepare(&duplicate, ProcessSpec::internal()),
            Err(AudioProcessError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn legal_minimum_and_maximum_blocks_process() {
        let mut chain = AudioEffectChain::prepare(
            &AudioEffectChainConfig::legacy_default_master(),
            ProcessSpec::internal(),
        )
        .unwrap();
        let mut one_left = [0.0];
        let mut one_right = [0.0];
        chain.process(&mut one_left, &mut one_right);
        let mut max_left = vec![0.0; 2_048];
        let mut max_right = vec![0.0; 2_048];
        chain.process(&mut max_left, &mut max_right);
    }

    #[test]
    fn invalid_process_shape_is_rejected_before_slot_entry() {
        let processor = TestProcessor::new(0, 0, 1.0, 0.0);
        let entries = Arc::clone(&processor.entries);
        let mut chain = test_chain(vec![(AudioEffectId(0), processor, true)]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut left = [0.0];
            let mut right = [0.0, 0.0];
            chain.process(&mut left, &mut right);
        }));
        assert!(result.is_err());
        assert_eq!(entries.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn legacy_processor_sanitizes_non_finite_values() {
        let config = AudioEffectChainConfig::legacy_default_master();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        let mut left = [f32::NAN, f32::INFINITY];
        let mut right = [f32::NEG_INFINITY, 0.0];
        chain.process(&mut left, &mut right);
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
    }

    #[test]
    fn compressor_slot_prepares_processes_and_updates_in_place() {
        let mut config = AudioEffectChainConfig::default();
        let id = config.add(AudioEffectKind::Compressor).unwrap();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();

        // Drive a sustained 0 dBFS signal through legal-sized blocks until the
        // detector settles; the default compressor pulls this well below unity.
        let mut settled = 1.0f32;
        for _ in 0..64 {
            let mut left = vec![1.0f32; 1_024];
            let mut right = left.clone();
            chain.process(&mut left, &mut right);
            settled = left[left.len() - 1];
        }
        assert!(
            settled < 0.5,
            "compressor slot did not reduce a sustained 0 dBFS input (settled at {settled})"
        );

        // The typed update path accepts a matching variant and rejects a mismatch.
        let replacement = CompressorConfig {
            ratio: 1.0,
            ..Default::default()
        };
        chain
            .update_slot(id, &AudioEffectConfig::Compressor(replacement))
            .unwrap();
        assert!(chain
            .update_slot(id, &AudioEffectConfig::LegacySoftLimiter)
            .is_err());
    }

    #[test]
    fn true_peak_limiter_slot_adds_248_frames_without_bypass_shift() {
        let mut config = AudioEffectChainConfig::default();
        let id = config.add(AudioEffectKind::TruePeakLimiter).unwrap();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        assert_eq!(chain.latency_frames(), 248);
        // Disabling the slot bypasses the audio but the delay line still runs,
        // so the reported latency must not move — a chain that reported 0 while
        // disabled would tear the export's compensation on every toggle.
        chain.set_enabled(id, false).unwrap();
        assert_eq!(chain.latency_frames(), 248);
    }

    #[test]
    fn enabled_delay_contributes_tail_and_updates_without_reprepare() {
        let mut config = AudioEffectChainConfig::default();
        let id = config.add(AudioEffectKind::Delay).unwrap();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        let before = chain.tail_frames();
        let next = DelayConfig {
            feedback: 0.8,
            ..Default::default()
        };
        chain
            .update_slot(id, &AudioEffectConfig::Delay(next))
            .unwrap();
        assert!(chain.tail_frames() > before);
    }

    #[test]
    fn registered_reverb_prepares_and_contributes_tail() {
        let mut config = AudioEffectChainConfig::default();
        let id = config.add(AudioEffectKind::Reverb).unwrap();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        assert_eq!(chain.latency_frames(), 0);
        assert!(chain.tail_frames() > 0);

        chain
            .update_slot(
                id,
                &AudioEffectConfig::Reverb(ReverbConfig {
                    damping: 0.9,
                    ..Default::default()
                }),
            )
            .unwrap();
        let mut left = vec![0.0; 256];
        let mut right = vec![0.0; 256];
        left[0] = 1.0;
        right[0] = 1.0;
        chain.process(&mut left, &mut right);
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
    }

    #[test]
    fn cross_effect_gate_preserves_timing_updates_configs_and_allocates_nothing() {
        let mut config = AudioEffectChainConfig::default();
        let compressor = config.add(AudioEffectKind::Compressor).unwrap();
        let limiter = config.add(AudioEffectKind::TruePeakLimiter).unwrap();
        let noise_reduction = config.add(AudioEffectKind::NoiseReduction).unwrap();
        let reverb = config.add(AudioEffectKind::Reverb).unwrap();
        let delay = config.add(AudioEffectKind::Delay).unwrap();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();

        assert_eq!(chain.latency_frames(), 1_016);
        assert!(chain.tail_frames() > 0);
        assert!(chain.tail_frames() <= MAX_TAIL_FRAMES);

        chain.set_enabled(noise_reduction, false).unwrap();
        assert_eq!(chain.latency_frames(), 1_016);
        chain.set_enabled(noise_reduction, true).unwrap();

        chain
            .update_slot(
                compressor,
                &AudioEffectConfig::Compressor(CompressorConfig {
                    ratio: 2.0,
                    ..Default::default()
                }),
            )
            .unwrap();
        chain
            .update_slot(
                limiter,
                &AudioEffectConfig::TruePeakLimiter(TruePeakLimiterConfig {
                    ceiling_dbtp: -2.0,
                    ..Default::default()
                }),
            )
            .unwrap();
        chain
            .update_slot(
                noise_reduction,
                &AudioEffectConfig::NoiseReduction(NoiseReductionConfig {
                    maximum_reduction_db: 12.0,
                    ..Default::default()
                }),
            )
            .unwrap();
        chain
            .update_slot(
                reverb,
                &AudioEffectConfig::Reverb(ReverbConfig {
                    damping: 0.8,
                    ..Default::default()
                }),
            )
            .unwrap();
        chain
            .update_slot(
                delay,
                &AudioEffectConfig::Delay(DelayConfig {
                    feedback: 0.2,
                    ..Default::default()
                }),
            )
            .unwrap();

        let mut left = [0.0f32; 256];
        let mut right = [0.0f32; 256];
        left[0] = 1.0;
        right[0] = 1.0;
        for _ in 0..8 {
            chain.process(&mut left, &mut right);
        }

        PROCESS_ALLOCATIONS.with(|count| count.set(0));
        COUNT_PROCESS_ALLOCATIONS.with(|enabled| enabled.set(true));
        for _ in 0..32 {
            chain.process(&mut left, &mut right);
        }
        COUNT_PROCESS_ALLOCATIONS.with(|enabled| enabled.set(false));
        let allocations = PROCESS_ALLOCATIONS.with(Cell::get);
        assert_eq!(allocations, 0, "processing allocated {allocations} times");
        assert!(left.iter().chain(&right).all(|sample| sample.is_finite()));
    }

    #[test]
    fn chain_caps_multiple_long_tails_at_1440000_frames() {
        let mut config = AudioEffectChainConfig::default();
        let first = config.add(AudioEffectKind::Delay).unwrap();
        let second = config.add(AudioEffectKind::Delay).unwrap();
        let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        // Two maximum-length, high-feedback delays each estimate a multi-second
        // tail; summed they dwarf the 30 s (1,440,000-frame) aggregate ceiling.
        let long = || {
            AudioEffectConfig::Delay(DelayConfig {
                left_delay_ms: 2_000.0,
                right_delay_ms: 2_000.0,
                feedback: 0.9,
                ..Default::default()
            })
        };
        chain.update_slot(first, &long()).unwrap();
        chain.update_slot(second, &long()).unwrap();
        assert_eq!(chain.tail_frames(), 1_440_000);
    }
}
