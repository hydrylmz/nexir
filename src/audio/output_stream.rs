// src/audio/output_stream.rs

use crate::audio::ring_buffer::AudioRingBuffer;
use crate::sync::master_clock::MasterClock;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Sender},
    Arc, Mutex,
};

/// Prepared master-chain state used by the background preview renderer.
///
/// The renderer keeps chain latency out of the audible ring by consuming the
/// chain's startup output before publishing frames to the master ring.
pub struct MasterAudioProcessor {
    chain: crate::audio::effects::AudioEffectChain,
    preroll_remaining: usize,
    flush_remaining: usize,
}

impl MasterAudioProcessor {
    pub fn prepare(
        config: &crate::audio::effects::AudioEffectChainConfig,
    ) -> Result<Self, crate::audio::effects::AudioProcessError> {
        let chain = crate::audio::effects::AudioEffectChain::prepare(
            config,
            crate::audio::effects::ProcessSpec::internal(),
        )?;
        let preroll_remaining = chain.latency_frames();
        let flush_remaining = chain.latency_frames().saturating_add(chain.tail_frames());
        Ok(Self {
            chain,
            preroll_remaining,
            flush_remaining,
        })
    }

    pub fn latency_frames(&self) -> usize {
        self.chain.latency_frames()
    }

    pub fn tail_frames(&self) -> usize {
        self.chain.tail_frames()
    }

    pub fn process_block(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        interleaved: &mut [f32],
    ) -> usize {
        assert_eq!(left.len(), right.len());
        assert!(interleaved.len() >= left.len() * 2);
        self.chain.process(left, right);

        let discard = self.preroll_remaining.min(left.len());
        self.preroll_remaining -= discard;
        let audible = &left[discard..];
        let audible_right = &right[discard..];
        for (frame, (&left, &right)) in audible.iter().zip(audible_right).enumerate() {
            interleaved[frame * 2] = left;
            interleaved[frame * 2 + 1] = right;
        }
        audible.len()
    }

    pub fn flush_tail(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        interleaved: &mut [f32],
    ) -> usize {
        assert_eq!(left.len(), right.len());
        assert!(interleaved.len() >= left.len() * 2);
        let frames = self.flush_remaining.min(left.len());
        if frames == 0 {
            return 0;
        }
        left[..frames].fill(0.0);
        right[..frames].fill(0.0);
        self.chain
            .process(&mut left[..frames], &mut right[..frames]);
        self.flush_remaining -= frames;
        let discard = self.preroll_remaining.min(frames);
        self.preroll_remaining -= discard;
        for (frame, (&left, &right)) in left[discard..frames]
            .iter()
            .zip(&right[discard..frames])
            .enumerate()
        {
            interleaved[frame * 2] = left;
            interleaved[frame * 2 + 1] = right;
        }
        frames - discard
    }

    pub fn reset(&mut self) {
        self.chain.reset();
        self.preroll_remaining = self.chain.latency_frames();
        self.flush_remaining = self
            .chain
            .latency_frames()
            .saturating_add(self.chain.tail_frames());
    }
}

/// Source rings owned by the background master renderer.
pub type MixerBusList = Arc<Mutex<Vec<Arc<AudioRingBuffer>>>>;

pub struct MasterAudioRenderer {
    shutdown: Arc<AtomicBool>,
    _thread: Option<std::thread::JoinHandle<()>>,
    command_tx: Sender<RendererCommand>,
    pub master_ring: Arc<AudioRingBuffer>,
    pub source_rings: MixerBusList,
}

enum RendererCommand {
    Reset,
    ReplaceChain(MasterAudioProcessor),
    Finish,
}

impl MasterAudioRenderer {
    pub fn start(
        source_rings: MixerBusList,
        master_ring: Arc<AudioRingBuffer>,
        config: crate::audio::effects::AudioEffectChainConfig,
    ) -> Result<Self, crate::audio::effects::AudioProcessError> {
        let processor = MasterAudioProcessor::prepare(&config)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let sources_thread = Arc::clone(&source_rings);
        let master_thread = Arc::clone(&master_ring);
        let (command_tx, command_rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            const BLOCK: usize = 1024;
            let mut left = [0.0f32; BLOCK];
            let mut right = [0.0f32; BLOCK];
            let mut interleaved = [0.0f32; BLOCK * 2];
            let mut scratch = [0.0f32; BLOCK * 2];
            let mut processor = processor;
            let mut finish_requested = false;
            let mut finished = false;
            while !shutdown_thread.load(Ordering::Relaxed) {
                while let Ok(command) = command_rx.try_recv() {
                    match command {
                        RendererCommand::Reset => {
                            processor.reset();
                            finish_requested = false;
                            finished = false;
                        }
                        RendererCommand::ReplaceChain(replacement) => {
                            processor = replacement;
                            finish_requested = false;
                            finished = false;
                        }
                        RendererCommand::Finish => finish_requested = true,
                    }
                }
                if finished {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                if master_thread.available_write() < BLOCK * 2 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                left.fill(0.0);
                right.fill(0.0);
                let sources = match sources_thread.lock() {
                    Ok(sources) => sources,
                    Err(_) => continue,
                };
                let has_input = sources.iter().any(|source| source.available_read() > 0);
                for source in sources.iter() {
                    source.read(&mut scratch);
                    for frame in 0..BLOCK {
                        left[frame] += scratch[frame * 2];
                        right[frame] += scratch[frame * 2 + 1];
                    }
                }
                drop(sources);
                let written = if finish_requested && !has_input {
                    let written = processor.flush_tail(&mut left, &mut right, &mut interleaved);
                    if written == 0 {
                        finished = true;
                    }
                    written
                } else {
                    processor.process_block(&mut left, &mut right, &mut interleaved)
                };
                master_thread.write(&interleaved[..written * 2]);
            }
        });
        Ok(Self {
            shutdown,
            _thread: Some(thread),
            command_tx,
            master_ring,
            source_rings,
        })
    }

    pub fn reset(&self) {
        let _ = self.command_tx.send(RendererCommand::Reset);
        self.master_ring.clear();
        if let Ok(sources) = self.source_rings.lock() {
            for source in sources.iter() {
                source.clear();
            }
        }
    }

    /// Flush the prepared chain after all source decoders have reached EOF.
    pub fn finish(&self) {
        let _ = self.command_tx.send(RendererCommand::Finish);
    }

    /// Prepare a replacement chain away from the render thread and publish it
    /// at the next block boundary.
    pub fn replace_chain(
        &self,
        config: &crate::audio::effects::AudioEffectChainConfig,
    ) -> Result<(), crate::audio::effects::AudioProcessError> {
        let replacement = MasterAudioProcessor::prepare(config)?;
        self.command_tx
            .send(RendererCommand::ReplaceChain(replacement))
            .map_err(|_| {
                crate::audio::effects::AudioProcessError::InvalidConfiguration(
                    "preview renderer has stopped",
                )
            })
    }
}

impl Drop for MasterAudioRenderer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(thread) = self._thread.take() {
            let _ = thread.join();
        }
    }
}

pub struct AudioOutputStream {
    /// cpal stream handle. Kept alive as long as audio should play.
    /// Dropping this stops audio output.
    _stream: cpal::Stream,
    pub config: cpal::StreamConfig,
}

impl AudioOutputStream {
    /// Open the default audio output device and start streaming.
    pub fn open(
        master_ring: Arc<AudioRingBuffer>,
        clock: Arc<MasterClock>,
    ) -> Result<Self, AudioStreamError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioStreamError::NoOutputDevice)?;

        let config = cpal::StreamConfig {
            channels: 2,
            sample_rate: cpal::SampleRate(48_000),
            buffer_size: cpal::BufferSize::Fixed(1024),
        };

        let master_ring_cb = Arc::clone(&master_ring);
        let clock_cb = Arc::clone(&clock);

        let stream = device
            .build_output_stream(
                &config,
                move |output: &mut [f32], _info: &cpal::OutputCallbackInfo| {
                    audio_callback(output, &master_ring_cb, &clock_cb);
                },
                move |err| {
                    eprintln!("cpal stream error: {err}");
                },
                None,
            )
            .map_err(AudioStreamError::BuildStream)?;

        stream.play().map_err(AudioStreamError::Play)?;

        Ok(Self {
            _stream: stream,
            config,
        })
    }

    pub fn play(&self) -> Result<(), cpal::PlayStreamError> {
        self._stream.play()
    }

    pub fn pause(&self) -> Result<(), cpal::PauseStreamError> {
        self._stream.pause()
    }
}

/// Real-time audio callback: drains the already-rendered master ring.
/// Runs on the CPAL audio thread — must never block, allocate, or process DSP.
fn audio_callback(output: &mut [f32], master_ring: &AudioRingBuffer, clock: &MasterClock) {
    master_ring.read(output);
    clock.advance_samples(output.len() / 2);
}

#[derive(Debug)]
pub enum AudioStreamError {
    NoOutputDevice,
    UnsupportedConfig(cpal::SupportedStreamConfigsError),
    BuildStream(cpal::BuildStreamError),
    Play(cpal::PlayStreamError),
}

#[cfg(test)]
mod tests {
    use super::{audio_callback, MasterAudioProcessor};
    use crate::audio::effects::{AudioEffectChainConfig, AudioEffectKind};
    use crate::audio::ring_buffer::AudioRingBuffer;
    use crate::sync::master_clock::MasterClock;
    use crate::timeline::rational::Rational;
    use std::sync::Arc;

    #[test]
    fn callback_only_drains_master_ring_and_advances_clock() {
        let ring = AudioRingBuffer::new(16);
        ring.write(&[0.25, -0.5, 0.75, -1.0]);
        let clock = MasterClock::new(
            Rational {
                num: 1,
                den: 90_000,
            },
            48_000,
        );
        let mut output = [0.0; 4];

        audio_callback(&mut output, &ring, &clock);

        assert_eq!(output, [0.25, -0.5, 0.75, -1.0]);
        assert_eq!(clock.pts(), 3);
        assert_eq!(ring.available_read(), 0);
        let _: Arc<AudioRingBuffer> = ring;
    }

    #[test]
    fn renderer_discards_chain_latency_before_filling_master_ring() {
        let mut config = AudioEffectChainConfig::default();
        config.add(AudioEffectKind::TruePeakLimiter).unwrap();
        let mut processor = MasterAudioProcessor::prepare(&config).unwrap();
        let mut left = vec![0.25; 1024];
        let mut right = left.clone();
        let mut output = vec![0.0; 2048];

        let written = processor.process_block(&mut left, &mut right, &mut output);

        assert_eq!(written, 1024 - processor.latency_frames());
        assert!(output[..written * 2].iter().any(|sample| *sample != 0.0));
    }

    #[test]
    fn renderer_reset_restores_latency_preroll() {
        let mut config = AudioEffectChainConfig::default();
        config.add(AudioEffectKind::TruePeakLimiter).unwrap();
        let mut processor = MasterAudioProcessor::prepare(&config).unwrap();
        let mut left = vec![0.25; 1024];
        let mut right = left.clone();
        let mut output = vec![0.0; 2048];

        processor.process_block(&mut left, &mut right, &mut output);
        processor.reset();
        left.fill(0.25);
        right.fill(0.25);

        let written = processor.process_block(&mut left, &mut right, &mut output);

        assert_eq!(written, 1024 - processor.latency_frames());
    }

    #[test]
    fn renderer_flushes_bounded_effect_tail_after_input_ends() {
        let mut config = AudioEffectChainConfig::default();
        config.add(AudioEffectKind::Delay).unwrap();
        let mut processor = MasterAudioProcessor::prepare(&config).unwrap();
        let mut left = vec![0.0; 1024];
        let mut right = vec![0.0; 1024];
        left[0] = 1.0;
        right[0] = 1.0;
        let mut output = vec![0.0; 2048];
        let mut flush_left = vec![0.0; 1024];
        let mut flush_right = vec![0.0; 1024];
        let mut flushed_total = 0;
        let mut nonzero = false;

        processor.process_block(&mut left, &mut right, &mut output);
        loop {
            let flushed = processor.flush_tail(&mut flush_left, &mut flush_right, &mut output);
            if flushed == 0 {
                break;
            }
            flushed_total += flushed;
            nonzero |= output[..flushed * 2]
                .iter()
                .any(|sample| sample.abs() > 1e-6);
        }

        assert_eq!(flushed_total, processor.tail_frames());
        assert!(nonzero);
    }

    #[test]
    fn renderer_matches_direct_chain_after_latency_preroll() {
        let mut config = AudioEffectChainConfig::default();
        config.add(AudioEffectKind::TruePeakLimiter).unwrap();
        let mut processor = MasterAudioProcessor::prepare(&config).unwrap();
        let mut direct = crate::audio::effects::AudioEffectChain::prepare(
            &config,
            crate::audio::effects::ProcessSpec::internal(),
        )
        .unwrap();
        let input_left: Vec<f32> = (0..3_000)
            .map(|index| (index as f32).sin() * 0.25)
            .collect();
        let input_right: Vec<f32> = input_left.iter().map(|sample| sample * 0.75).collect();
        let mut rendered = Vec::new();
        let mut expected = Vec::new();
        let mut offset = 0;
        let mut expected_preroll = direct.latency_frames();
        for block in [700, 1024, 512, 764] {
            let end = offset + block;
            let mut left = input_left[offset..end].to_vec();
            let mut right = input_right[offset..end].to_vec();
            let mut expected_left = left.clone();
            let mut expected_right = right.clone();
            let mut output = vec![0.0; block * 2];
            let written = processor.process_block(&mut left, &mut right, &mut output);
            rendered.extend_from_slice(&output[..written * 2]);

            direct.process(&mut expected_left, &mut expected_right);
            let discard = expected_preroll.min(block);
            expected_preroll -= discard;
            expected.extend(
                expected_left[discard..]
                    .iter()
                    .zip(&expected_right[discard..])
                    .flat_map(|(&left, &right)| [left, right]),
            );
            offset = end;
        }

        assert_eq!(rendered.len(), expected.len());
        for (actual, expected) in rendered.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    #[test]
    fn renderer_finish_flushes_tail_after_source_input_ends() {
        let source = AudioRingBuffer::new(1 << 15);
        let sources =
            std::sync::Arc::new(std::sync::Mutex::new(vec![std::sync::Arc::clone(&source)]));
        let master = AudioRingBuffer::new(1 << 16);
        let mut config = AudioEffectChainConfig::default();
        config.add(AudioEffectKind::Delay).unwrap();
        let renderer = super::MasterAudioRenderer::start(
            std::sync::Arc::clone(&sources),
            std::sync::Arc::clone(&master),
            config,
        )
        .unwrap();

        let mut input = vec![0.0; 2048];
        input[0] = 1.0;
        input[1] = 1.0;
        source.write(&input);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while master.available_read() == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(
            master.available_read() > 0,
            "renderer did not consume source input"
        );
        let before_finish = master.available_read();

        renderer.finish();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while master.available_read() <= before_finish && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(
            master.available_read() > before_finish,
            "renderer did not publish the bounded tail after finish"
        );
    }
}
