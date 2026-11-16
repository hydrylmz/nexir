// src/audio/output_stream.rs

use crate::audio::ring_buffer::AudioRingBuffer;
use crate::sync::master_clock::MasterClock;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

/// Source rings owned by the background master renderer.
pub type MixerBusList = Arc<Mutex<Vec<Arc<AudioRingBuffer>>>>;

pub struct MasterAudioRenderer {
    shutdown: Arc<AtomicBool>,
    _thread: Option<std::thread::JoinHandle<()>>,
    pub master_ring: Arc<AudioRingBuffer>,
    pub source_rings: MixerBusList,
}

impl MasterAudioRenderer {
    pub fn start(
        source_rings: MixerBusList,
        master_ring: Arc<AudioRingBuffer>,
        config: crate::audio::effects::AudioEffectChainConfig,
    ) -> Result<Self, crate::audio::effects::AudioProcessError> {
        let mut chain = crate::audio::effects::AudioEffectChain::prepare(
            &config,
            crate::audio::effects::ProcessSpec::internal(),
        )?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let sources_thread = Arc::clone(&source_rings);
        let master_thread = Arc::clone(&master_ring);
        let thread = std::thread::spawn(move || {
            const BLOCK: usize = 1024;
            let mut left = [0.0f32; BLOCK];
            let mut right = [0.0f32; BLOCK];
            let mut interleaved = [0.0f32; BLOCK * 2];
            let mut scratch = [0.0f32; BLOCK * 2];
            while !shutdown_thread.load(Ordering::Relaxed) {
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
                for source in sources.iter() {
                    source.read(&mut scratch);
                    for frame in 0..BLOCK {
                        left[frame] += scratch[frame * 2];
                        right[frame] += scratch[frame * 2 + 1];
                    }
                }
                drop(sources);
                chain.process(&mut left, &mut right);
                for frame in 0..BLOCK {
                    interleaved[frame * 2] = left[frame];
                    interleaved[frame * 2 + 1] = right[frame];
                }
                master_thread.write(&interleaved);
            }
        });
        Ok(Self {
            shutdown,
            _thread: Some(thread),
            master_ring,
            source_rings,
        })
    }

    pub fn reset(&self) {
        self.master_ring.clear();
        if let Ok(sources) = self.source_rings.lock() {
            for source in sources.iter() {
                source.clear();
            }
        }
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
    use super::audio_callback;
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
}
