// src/audio/output_stream.rs

use crate::audio::ring_buffer::AudioRingBuffer;
use crate::sync::master_clock::{now_ns, MasterClock};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{
    atomic::{AtomicBool, AtomicI64, Ordering},
    mpsc::{self, Sender},
    Arc, Mutex,
};
use std::time::Duration;

/// How long the picture may wait for the first audible sample before the clock
/// is released anyway. Covers a decoder whose file never yields audio.
pub const CLOCK_GATE_TIMEOUT: Duration = Duration::from_millis(250);

/// Holds the master clock back until real audio is on its way to the device.
///
/// The audio callback advances the master clock for every frame it drains, and
/// the callback drains filler as well as signal, so any sample published ahead
/// of the first real one moves the playhead before anything is audible. The
/// renderer arms this gate when playback (re)starts and primes it when it
/// publishes the first block that actually came from a source ring; until then
/// the callback emits silence and leaves the clock at the seek target.
///
/// Two things stop a timeline that has no audio at all from freezing under this rule:
/// [`AudioGate::expects_audio`], which says no source ring is registered so silence is
/// the correct content and the playhead keeps wall time, and failing that the timeout,
/// which is the backstop for a source that is registered and never delivers.
pub struct AudioGate {
    primed: AtomicBool,
    /// Whether an audio stream exists at the position the callback is filling.
    ///
    /// The two cases look identical from the ring - it is empty either way - and need
    /// opposite answers. Audio that has not arrived yet must not move the playhead; a
    /// stretch of timeline with no audio stream at all is genuinely silent, so its
    /// silence is real media time and the playhead has to keep up with the wall clock,
    /// or a video-only clip would freeze forever. The renderer sets this from whether
    /// any source ring is registered; the callback branches on it.
    expects_audio: AtomicBool,
    armed_ns: AtomicI64,
    timeout_ns: i64,
}

impl AudioGate {
    /// A waiting gate: not primed, audio expected, timeout counted from now.
    pub fn new(timeout: Duration) -> Arc<Self> {
        Arc::new(Self {
            primed: AtomicBool::new(false),
            expects_audio: AtomicBool::new(true),
            armed_ns: AtomicI64::new(now_ns()),
            timeout_ns: timeout.as_nanos() as i64,
        })
    }

    /// A gate that never holds the clock back, for callers with no renderer that
    /// could ever prime it.
    pub fn always_primed(timeout: Duration) -> Arc<Self> {
        let gate = Self::new(timeout);
        gate.prime();
        gate
    }

    /// Wait again for the next audible block. Called on seek and on playback start.
    pub fn arm(&self) {
        self.primed.store(false, Ordering::Relaxed);
        // Assume audio is expected until the renderer says otherwise: a source ring is
        // registered a moment after playback starts, and the conservative answer during
        // that gap is to hold the playhead rather than to run it forward.
        self.expects_audio.store(true, Ordering::Relaxed);
        self.armed_ns.store(now_ns(), Ordering::Relaxed);
    }

    /// An audible block has been published.
    pub fn prime(&self) {
        self.primed.store(true, Ordering::Relaxed);
    }

    pub fn is_primed(&self) -> bool {
        self.primed.load(Ordering::Relaxed)
    }

    /// Called by the renderer once per block: `false` when no source ring is
    /// registered, meaning the timeline is silent here.
    pub fn set_audio_expected(&self, expected: bool) {
        self.expects_audio.store(expected, Ordering::Relaxed);
    }

    /// Whether the callback's silence is a placeholder (`true`) or the correct media
    /// content (`false`). Safe for the audio thread: one atomic load.
    pub fn expects_audio(&self) -> bool {
        self.expects_audio.load(Ordering::Relaxed)
    }

    /// Milliseconds spent waiting for an audible block since the gate was armed.
    pub fn waited_ms(&self) -> u64 {
        let elapsed_ns = now_ns().saturating_sub(self.armed_ns.load(Ordering::Relaxed));
        (elapsed_ns.max(0) / 1_000_000) as u64
    }

    /// Whether the callback may drain the master ring and advance the clock.
    /// Safe to call from the audio thread: two atomic loads and a clock read.
    pub fn may_advance_clock(&self) -> bool {
        if self.is_primed() {
            return true;
        }
        now_ns().saturating_sub(self.armed_ns.load(Ordering::Relaxed)) >= self.timeout_ns
    }
}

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
    gate: Arc<AudioGate>,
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
        gate: Arc<AudioGate>,
    ) -> Result<Self, crate::audio::effects::AudioProcessError> {
        let processor = MasterAudioProcessor::prepare(&config)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let sources_thread = Arc::clone(&source_rings);
        let master_thread = Arc::clone(&master_ring);
        let gate_thread = Arc::clone(&gate);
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
                            gate_thread.arm();
                            finish_requested = false;
                            finished = false;
                        }
                        RendererCommand::ReplaceChain(replacement) => {
                            processor = replacement;
                            gate_thread.arm();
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
                // Tells the callback which kind of silence this is: no registered source
                // means the timeline is silent here and the playhead keeps wall time,
                // while a registered source with nothing in it is audio that has not
                // arrived and must not move the playhead. Checked here rather than in the
                // callback because the callback may not lock a mutex.
                gate_thread.set_audio_expected(!sources.is_empty());
                if !has_input && !finish_requested {
                    // No source has produced anything since the gate was armed. A block
                    // built here would be filler: it reaches the callback as silence, the
                    // callback moves the master clock through it, and the playhead runs
                    // ahead of the first audible sample by exactly its length.
                    drop(sources);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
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
                    let written = processor.process_block(&mut left, &mut right, &mut interleaved);
                    // Primed only when something was actually published: a chain with
                    // latency discards its first frames as preroll, and priming on a
                    // block that published nothing would let the clock run through the
                    // preroll exactly like the filler this gate exists to keep out.
                    if has_input && written > 0 {
                        if !gate_thread.is_primed() {
                            log::info!(
                                "[audio] first audible block published {} ms after the clock \
                                 gate was armed",
                                gate_thread.waited_ms()
                            );
                        }
                        gate_thread.prime();
                    }
                    written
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
            gate,
        })
    }

    /// The gate shared with the audio callback, for callers that need to inspect it.
    pub fn gate(&self) -> Arc<AudioGate> {
        Arc::clone(&self.gate)
    }

    pub fn reset(&self) {
        // Re-arm before anything is cleared so the callback cannot advance the
        // clock through the empty ring in the window before real audio returns.
        self.gate.arm();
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
        gate: Arc<AudioGate>,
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
        let gate_cb = Arc::clone(&gate);

        let stream = device
            .build_output_stream(
                &config,
                move |output: &mut [f32], _info: &cpal::OutputCallbackInfo| {
                    audio_callback(output, &master_ring_cb, &clock_cb, &gate_cb);
                },
                move |err| {
                    log::error!("[audio] cpal stream error: {err}");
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
/// Runs on the CPAL audio thread — must never block, allocate, process DSP, or
/// advance the clock through audio that has not been heard yet.
fn audio_callback(
    output: &mut [f32],
    master_ring: &AudioRingBuffer,
    clock: &MasterClock,
    gate: &AudioGate,
) {
    if !gate.expects_audio() {
        // No clip at this position has an audio stream. The device still needs feeding,
        // the queued tail (if any) still has to play out, and the silence between them
        // is the real content of the timeline, so the playhead advances by everything
        // this buffer covers. This is the case that must not be held back: a
        // video-only clip has no block to prime the gate with, so holding here would
        // freeze the picture for as long as the clip lasts.
        master_ring.read(output);
        clock.advance_samples(output.len() / 2);
        return;
    }
    if !gate.may_advance_clock() {
        // Nothing audible has been published since the gate was armed. Emit
        // silence and leave the playhead at the point playback was asked for;
        // the queued samples, if any, stay queued until the gate opens.
        output.fill(0.0);
        return;
    }
    // Advancing by `output.len()` rather than by what was read was the second half of
    // the reported offset: when the ring runs dry `read` zero-pads to keep feeding the
    // device, and counting that padding moved the playhead through media time that was
    // never heard. It mattered as soon as the gate's timeout expired — a decoder that
    // took 800 ms to deliver let the clock run 550 ms of padding, and that drift was
    // permanent because the playhead is this clock. The device is still fed the same
    // continuous stream of zeros; only the clock's bookkeeping changed.
    let samples = master_ring.read(output);
    if samples > 0 {
        clock.advance_samples(samples / 2);
    }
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
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn clock() -> Arc<MasterClock> {
        MasterClock::new(
            Rational {
                num: 1,
                den: 90_000,
            },
            48_000,
        )
    }

    #[test]
    fn callback_only_drains_master_ring_and_advances_clock() {
        let ring = AudioRingBuffer::new(16);
        ring.write(&[0.25, -0.5, 0.75, -1.0]);
        let clock = clock();
        let gate = crate::audio::output_stream::AudioGate::always_primed(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        let mut output = [0.0; 4];

        audio_callback(&mut output, &ring, &clock, &gate);

        assert_eq!(output, [0.25, -0.5, 0.75, -1.0]);
        assert_eq!(clock.pts(), 3);
        assert_eq!(ring.available_read(), 0);
        let _: Arc<AudioRingBuffer> = ring;
    }

    #[test]
    fn callback_holds_clock_and_ring_until_the_gate_is_primed() {
        let ring = AudioRingBuffer::new(16);
        ring.write(&[0.25, -0.5, 0.75, -1.0]);
        let clock = clock();
        let gate = crate::audio::output_stream::AudioGate::new(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        let mut output = [1.0; 4];

        audio_callback(&mut output, &ring, &clock, &gate);

        assert_eq!(output, [0.0; 4], "an unprimed gate must emit silence");
        assert_eq!(clock.pts(), 0, "an unprimed gate must not move the clock");
        assert_eq!(
            ring.available_read(),
            4,
            "an unprimed gate must leave the queued audio queued"
        );

        gate.prime();
        let mut output = [0.0; 4];
        audio_callback(&mut output, &ring, &clock, &gate);
        assert_eq!(output, [0.25, -0.5, 0.75, -1.0]);
        assert_eq!(clock.pts(), 3);
    }

    #[test]
    fn gate_releases_the_clock_once_its_timeout_expires() {
        let gate = crate::audio::output_stream::AudioGate::new(Duration::from_millis(10));
        assert!(!gate.may_advance_clock());
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            gate.may_advance_clock(),
            "a clip that never produces audio must not stall the picture forever"
        );
    }

    #[test]
    fn gate_arms_again_on_reset() {
        let gate = crate::audio::output_stream::AudioGate::always_primed(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        gate.arm();
        assert!(!gate.is_primed());
        assert!(!gate.may_advance_clock());
    }

    /// A decoder that needs 800 ms for its first block must not move the picture.
    ///
    /// This is deliberately measured ACROSS the gate's 250 ms timeout, not inside it:
    /// the hold is gone by 250 ms, so from there to 800 ms the callback drains a ring
    /// the renderer has left empty, and `AudioRingBuffer::read` zero-pads to keep the
    /// device fed. Counting that padding — `advance(output.len())` instead of the
    /// samples actually read — ran the playhead through ~550 ms of media time that was
    /// never heard, and the offset was permanent because the playhead IS this clock.
    /// The gate alone did not prevent it; this test fails with only the gate in place.
    #[test]
    fn a_decoder_later_than_the_gate_timeout_does_not_move_the_clock() {
        let source = AudioRingBuffer::new(1 << 15);
        let sources = Arc::new(Mutex::new(vec![Arc::clone(&source)]));
        // The app's real master ring size: 65,536 stereo frames of queue.
        let master = AudioRingBuffer::new(1 << 17);
        let clock = clock();
        let gate = crate::audio::output_stream::AudioGate::new(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        let _renderer = super::MasterAudioRenderer::start(
            Arc::clone(&sources),
            Arc::clone(&master),
            AudioEffectChainConfig::default(),
            Arc::clone(&gate),
        )
        .unwrap();

        // The CPAL callback, driven from this thread at its real cadence: one 10 ms
        // buffer (480 stereo frames) every 10 ms, which is what the device asks for at
        // the negotiated buffer size. Never started as a stream, so nothing but this
        // loop drains the ring and the sample counts stay exact.
        let mut output = [0.0f32; 960];
        let late_for = Duration::from_millis(800);
        let start = std::time::Instant::now();
        let mut callbacks = 0usize;
        while start.elapsed() < late_for {
            audio_callback(&mut output, &master, &clock, &gate);
            callbacks += 1;
            std::thread::sleep(Duration::from_millis(10));
        }

        // The window really did cross the timeout, and the callback really did drain
        // an empty ring: both are preconditions for what is being asserted, and
        // without them the clock sitting at zero would prove nothing.
        assert!(
            gate.waited_ms() >= crate::audio::output_stream::CLOCK_GATE_TIMEOUT.as_millis() as u64,
            "the gate must have timed out inside the window"
        );
        assert!(!gate.is_primed(), "no audio arrived, so nothing primed it");
        assert!(
            callbacks >= 20,
            "the callback only ran {callbacks} times in the window, too few drains to \
             conclude anything"
        );
        assert!(
            master.underrun_count() > 0,
            "the callback must have drained padding for the timeout to be tested"
        );
        assert_eq!(master.available_read(), 0);

        // Every padded read is one underrun, so the ring's own counter says exactly how
        // much silence the callback drained. The old code counted all of it as media
        // time, so the drift was (lateness - timeout) and it never came back.
        let padding_frames = master.underrun_count() as i64 * (output.len() / 2) as i64;
        assert_eq!(
            clock.pts(),
            0,
            "the callback drained {} frames of padding ({:.3} s at 48 kHz) and the old \
             code advanced the playhead through all of it while no sample was audible",
            padding_frames,
            padding_frames as f64 / 48_000.0
        );

        // The decoder arrives, late. Its audio has to play from the point playback was
        // asked for, so the first callback that puts a nonzero sample on the wire must
        // still find the clock at the start.
        source.write(&[0.5; 2048 * 2]);
        let mut first_sound_pts: Option<i64> = None;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while first_sound_pts.is_none() && std::time::Instant::now() < deadline {
            // Read the clock BEFORE the drain: the position the picture is at when the
            // first real sample reaches the output is the offset being measured.
            let pts_before = clock.pts();
            audio_callback(&mut output, &master, &clock, &gate);
            if output.iter().any(|s| *s != 0.0) {
                first_sound_pts = Some(pts_before);
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            first_sound_pts.is_some(),
            "the renderer never published the late source's audio"
        );
        assert!(gate.is_primed(), "the late block must prime the gate");
        assert_eq!(
            first_sound_pts.unwrap(),
            0,
            "audio that arrives late must still start where playback was asked for"
        );
    }

    /// A clip with no audio stream must not stop the picture.
    ///
    /// Nothing registers a source ring for such a clip, so nothing can ever prime the
    /// gate, and the playhead is the master clock. If "the ring is empty while audio is
    /// on its way" and "the ring is empty because there is no audio" were one state, the
    /// hold that fixes the reported offset would also freeze a video-only timeline
    /// forever. So this runs past the 250 ms the gate would release at and asserts the
    /// picture keeps wall time, then registers a real clip and asserts the hold returns.
    #[test]
    fn a_timeline_with_no_audio_keeps_the_picture_in_real_time() {
        let sources = Arc::new(Mutex::new(Vec::<Arc<AudioRingBuffer>>::new()));
        let master = AudioRingBuffer::new(1 << 17);
        let clock = clock();
        let gate = crate::audio::output_stream::AudioGate::new(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        let _renderer = super::MasterAudioRenderer::start(
            Arc::clone(&sources),
            Arc::clone(&master),
            AudioEffectChainConfig::default(),
            Arc::clone(&gate),
        )
        .unwrap();

        // The renderer decides this on its own thread, one iteration after it starts.
        // Waiting for the decision rather than racing it is what makes the exact frame
        // count below meaningful.
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while gate.expects_audio() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            !gate.expects_audio(),
            "the renderer must report that this timeline has no audio to play"
        );

        let mut output = [0.0f32; 960];
        let mut emitted_frames = 0i64;
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_millis(400) {
            audio_callback(&mut output, &master, &clock, &gate);
            emitted_frames += (output.len() / 2) as i64;
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            !gate.is_primed(),
            "a silent timeline has no block to prime the gate with"
        );
        assert!(!gate.expects_audio());
        assert_eq!(
            master.available_read(),
            0,
            "the renderer must still queue no filler; the callback keeps time itself"
        );
        assert_eq!(
            clock.pts(),
            emitted_frames * 90_000 / 48_000,
            "every frame handed to the device must count as media time exactly once"
        );

        // Now a clip with audio appears. The renderer notices the registration, and from
        // that moment an empty ring means "not yet" again, not "silent".
        let source = AudioRingBuffer::new(1 << 15);
        *sources.lock().unwrap() = vec![Arc::clone(&source)];
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while !gate.expects_audio() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            gate.expects_audio(),
            "the renderer must tell the callback audio is expected again"
        );

        let pts_before = clock.pts();
        for _ in 0..5 {
            audio_callback(&mut output, &master, &clock, &gate);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            clock.pts(),
            pts_before,
            "the playhead must stop again once the missing thing is a real clip's audio"
        );
    }

    #[test]
    fn renderer_publishes_nothing_until_a_source_has_data() {
        // The live startup case: the app registers a clip's ring as soon as it
        // decides the clip is audible, and the decode thread needs file-open time
        // before that ring holds anything.
        let source = AudioRingBuffer::new(1 << 15);
        let sources = Arc::new(Mutex::new(vec![Arc::clone(&source)]));
        let master = AudioRingBuffer::new(1 << 16);
        let gate = crate::audio::output_stream::AudioGate::new(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        // The renderer must stay alive for the whole test: dropping it joins its
        // thread and stops the pump.
        let _renderer = super::MasterAudioRenderer::start(
            Arc::clone(&sources),
            Arc::clone(&master),
            AudioEffectChainConfig::default(),
            Arc::clone(&gate),
        )
        .unwrap();

        // Eight times the master ring's span: the old pump filled the ring with
        // silence inside a millisecond of this window.
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            master.available_read(),
            0,
            "renderer published filler while no source had data"
        );
        assert!(!gate.is_primed());

        let mut input = vec![0.5; 2048];
        input[0] = -0.5;
        source.write(&input);

        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while master.available_read() == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(
            master.available_read() > 0,
            "renderer did not publish the first real block"
        );
        assert!(gate.is_primed(), "the first real block must prime the gate");
    }

    #[test]
    fn renderer_reset_arms_the_gate_and_clears_the_master_ring() {
        let source = AudioRingBuffer::new(1 << 15);
        let sources = Arc::new(Mutex::new(vec![Arc::clone(&source)]));
        let master = AudioRingBuffer::new(1 << 16);
        let gate = crate::audio::output_stream::AudioGate::new(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        let renderer = super::MasterAudioRenderer::start(
            Arc::clone(&sources),
            Arc::clone(&master),
            AudioEffectChainConfig::default(),
            Arc::clone(&gate),
        )
        .unwrap();

        source.write(&[0.5; 2048]);
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while master.available_read() == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(gate.is_primed());

        renderer.reset();

        assert!(!gate.is_primed(), "a reset must wait for new audio");
        assert_eq!(master.available_read(), 0, "a reset must drop queued audio");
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
    fn removed_source_leaves_no_audio_queued_after_reset() {
        // The live path for "clip deleted while playing": its ring is dropped from
        // the mixer list and the renderer is reset. The samples already mixed into
        // the master ring belong to the clip that no longer exists, so they must not
        // be what the operator hears next.
        let removed = AudioRingBuffer::new(1 << 15);
        let survivor = AudioRingBuffer::new(1 << 15);
        let sources = Arc::new(Mutex::new(vec![Arc::clone(&removed)]));
        let master = AudioRingBuffer::new(1 << 16);
        let gate = crate::audio::output_stream::AudioGate::new(
            crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
        );
        let renderer = super::MasterAudioRenderer::start(
            Arc::clone(&sources),
            Arc::clone(&master),
            AudioEffectChainConfig::default(),
            Arc::clone(&gate),
        )
        .unwrap();

        removed.write(&[0.5; 2048]);
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while master.available_read() == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(master.available_read() > 0);

        *sources.lock().unwrap() = vec![Arc::clone(&survivor)];
        renderer.reset();

        // Long enough for the renderer to have published several blocks had it still
        // held the removed clip's audio or filled the ring with silence.
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            master.available_read(),
            0,
            "the removed clip's audio was left queued for the callback to play"
        );
        assert!(!gate.is_primed());

        // The survivor still plays normally once it has data.
        survivor.write(&[-0.25; 2048]);
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while master.available_read() == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(
            master.available_read() > 0,
            "reset must not disable the renderer"
        );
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
            crate::audio::output_stream::AudioGate::always_primed(
                crate::audio::output_stream::CLOCK_GATE_TIMEOUT,
            ),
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
