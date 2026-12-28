// examples/audio_stop_probe.rs
//
// Why does preview playback stop in the middle of a clip?
//
// The operator's report: a clip stops on its own a few seconds in, with no key press, and
// the screen/audio capture shows the last flash and click at media 6.25 s while the later
// pairs never appear. The playhead is the master clock, the master clock is advanced only
// by `audio_callback`, and the callback advances it only by the samples it actually reads
// out of the master ring. So a playback that stops on its own is, in this design, a clock
// that stopped being fed.
//
// This probe wires the same components the preview uses, in the same sizes and with the
// same parameters `ui/src/app.rs` passes, and drives the audio callback at the cadence the
// device uses (480 stereo frames every 10 ms). No GPU, no window, no keyboard: the only
// things that can stop the clock here are the decoder, the renderer's "publish nothing
// until a source has data" rule, the clock gate and the ring buffers.
//
//   cargo run -p nexir --release --example audio_stop_probe -- <file.mp4>
//         [--start-ms N] [--clip-secs N] [--seek-at WALL_MS:MEDIA_MS] [--old-clock]
//         [--max-wall SECS]
//
// `--clip-secs` builds a clip shorter than the file, which is what a drop on the timeline
// or a trim produces. `--old-clock` restores the callback as it was before dce74cf, which
// advanced the clock by every frame it emitted instead of by what it read, so the two
// behaviours can be compared on the same fixture.
//
// It prints one line every 250 ms with the media position the clock has reached, then a
// verdict: either the clock reached the end of the clip, or it stopped, with the media
// position, the wall time it stopped at, and which component had nothing to give.

use nexir::audio::audio_decoder::AudioDecoder;
use nexir::audio::output_stream::{AudioGate, MasterAudioRenderer, CLOCK_GATE_TIMEOUT};
use nexir::audio::ring_buffer::AudioRingBuffer;
use nexir::audio::MixerBusList;
use nexir::io::demuxer::Demuxer;
use nexir::sync::master_clock::MasterClock;
use nexir::timeline::rational::{speed_scale_pts, Rational};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The project timebase the UI hard-codes for playback.
const TB: i64 = 90_000;
/// Same sizes as `NexirApp`: per-clip source ring and the one master ring.
const SOURCE_RING_SAMPLES: usize = 32_768;
const MASTER_RING_SAMPLES: usize = 1 << 17;
/// The CPAL callback's block and period at the negotiated size: `AudioOutputStream::open`
/// asks for a fixed 1024-frame buffer, so the device pulls 1024 frames about every 21 ms.
const CALLBACK_FRAMES: usize = 1024;
const CALLBACK_PERIOD: Duration = Duration::from_millis(21);

/// One clip's decoder, wired exactly like the app wires it: a ring registered in the mixer
/// list, and a shutdown flag that the app sets when the clip stops being active.
struct ClipAudio {
    shutdown: Arc<AtomicBool>,
    ring: Arc<AudioRingBuffer>,
}

/// Prints the library's own `log` lines, the same ones the app writes to its log file, so
/// the reason strings the app would have recorded are visible here too.
struct ProbeLogger;
impl log::Log for ProbeLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }
    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            println!(
                "    [log {:?}] {} - {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }
    fn flush(&self) {}
}

fn main() {
    let _ = log::set_boxed_logger(Box::new(ProbeLogger));
    log::set_max_level(log::LevelFilter::Info);

    let mut args = std::env::args().skip(1);
    let Some(path_arg) = args.next() else {
        eprintln!(
            "usage: audio_stop_probe <file> [--start-ms N] [--clip-secs N] [--seek-at W:M] \
                   [--old-clock] [--max-wall SECS]"
        );
        std::process::exit(2);
    };
    let path = PathBuf::from(path_arg);
    let mut start_ms = 0i64;
    let mut clip_secs: Option<i64> = None;
    let mut seek_at: Vec<i64> = Vec::new();
    let mut old_clock = false;
    let mut max_wall = 0u64;
    for arg in args {
        if let Some(v) = arg.strip_prefix("--start-ms=") {
            start_ms = v.parse().expect("--start-ms");
        } else if let Some(v) = arg.strip_prefix("--clip-secs=") {
            clip_secs = Some(v.parse().expect("--clip-secs"));
        } else if let Some(v) = arg.strip_prefix("--seek-at=") {
            seek_at = v
                .split(':')
                .map(|p| p.parse::<i64>().expect("--seek-at WALL_MS:MEDIA_MS"))
                .collect();
        } else if arg == "--old-clock" {
            old_clock = true;
        } else if let Some(v) = arg.strip_prefix("--max-wall=") {
            max_wall = v.parse().expect("--max-wall");
        } else {
            eprintln!("unknown argument: {arg}");
            std::process::exit(2);
        }
    }
    if !path.exists() {
        eprintln!("no such file: {path:?}");
        std::process::exit(2);
    }

    // The duration the app registers for the source: the container duration of the video
    // stream, overwritten by the audio stream's when it has one. A clip dropped on the
    // timeline gets that duration, or the 5 s default when the source reports none.
    let project_tb = Rational::new(1, TB);
    let (mut video_duration, mut audio_duration) = (0i64, 0i64);
    if let Ok(demuxer) = Demuxer::open(&path) {
        if let Some(stream) = demuxer.video_stream.as_ref() {
            video_duration = project_tb.from_pts(stream.duration, stream.time_base);
        }
        if let Some(stream) = demuxer.audio_stream.as_ref() {
            audio_duration = project_tb.from_pts(stream.duration, stream.time_base);
        }
    }
    let mut duration_pts = project_tb.from_pts(5 * 30, Rational::new(1, 1));
    if video_duration > 0 {
        duration_pts = video_duration;
    }
    if audio_duration > 0 {
        duration_pts = audio_duration;
    }
    if let Some(secs) = clip_secs {
        duration_pts = project_tb.from_pts(secs, Rational::new(1, 1));
    }
    println!(
        "file: {path:?}\nsource duration: video {video_duration} ({} s), audio {audio_duration} \
         ({} s)\nclip: {} pts = {} s, clock advance: {}",
        video_duration as f64 / TB as f64,
        audio_duration as f64 / TB as f64,
        duration_pts,
        duration_pts as f64 / TB as f64,
        if old_clock {
            "by every emitted frame, the rule before dce74cf"
        } else {
            "by the samples actually read, the rule since dce74cf"
        }
    );

    // The app's mixer list, master ring, clock and gate.
    let sources: MixerBusList = Arc::new(Mutex::new(Vec::new()));
    let master_ring = AudioRingBuffer::new(MASTER_RING_SAMPLES);
    let gate = AudioGate::new(CLOCK_GATE_TIMEOUT);
    let clock = MasterClock::new(project_tb, 48_000);

    // The operator's master chain, from the autosave: one legacy soft limiter.
    let chain: nexir::audio::effects::AudioEffectChainConfig = serde_json::from_str(
        r#"{"slots":[{"id":0,"enabled":true,"effect":{"type":"legacy_soft_limiter"}}],"next_id":1}"#,
    )
    .expect("chain config");
    let renderer = MasterAudioRenderer::start(
        Arc::clone(&sources),
        Arc::clone(&master_ring),
        chain,
        Arc::clone(&gate),
    )
    .expect("MasterAudioRenderer::start");

    let start_pts = project_tb.from_pts(start_ms, Rational::new(1, 1_000));
    clock.seek(start_pts);

    // Same clip parameters as `ActiveClipAudioInfo` for a clip at timeline 0 that starts at
    // the beginning of its source, at 1x speed, unmuted, no fades.
    let speed = 1.0f32;
    let source_in_pts = 0i64;
    let source_out_pts = source_in_pts + (duration_pts as f32 * speed).round() as i64;
    let mut clip = spawn_decoder(
        &path,
        &sources,
        project_tb,
        start_pts,
        source_in_pts,
        source_out_pts,
        speed,
    );
    let clip_end_pts = start_pts + duration_pts;
    println!(
        "playback armed at timeline pts {start_pts} ({} s), clip ends at timeline pts \
         {clip_end_pts}; decoder stops producing at source pts {source_out_pts}\n",
        start_pts as f64 / TB as f64
    );

    // The device's cadence, driven from this thread: this is the only consumer of the
    // master ring, exactly as in the app, where the CPAL callback is the only reader.
    let mut output = [0.0f32; CALLBACK_FRAMES * 2];
    let begin = Instant::now();
    let mut last_pts = clock.pts();
    let mut last_report = begin.elapsed();
    let mut heard_frames: u64 = 0;
    let mut emitted_frames: u64 = 0;
    let mut stalled_for = Duration::ZERO;
    let mut seek_done = seek_at.is_empty();
    let mut clip_end_heard_at: Option<Duration> = None;
    // Every `break` below sets it exactly once, and the only read is the verdict after the loop,
    // so it is declared uninitialised and immutable instead of with a placeholder the compiler
    // would prove dead.
    let stop_reason: String;
    let max_wall = Duration::from_secs(if max_wall > 0 {
        max_wall
    } else {
        (duration_pts / TB) as u64 + 10
    });

    loop {
        let wall = begin.elapsed();
        if !seek_done && wall >= Duration::from_millis(seek_at[0] as u64) {
            // What the app does when the playhead jumps or a clip stops being active: the
            // clip's decoder is replaced at the new position, the renderer is reset and the
            // clock is re-anchored. That is `force_seek`.
            println!(
                "\n--- force seek at wall {} ms to media {} ms (the app's force_seek) ---",
                wall.as_millis(),
                seek_at[1]
            );
            stop_decoder(clip, &sources);
            let seek_pts = project_tb.from_pts(seek_at[1], Rational::new(1, 1_000));
            clock.seek(seek_pts);
            renderer.reset();
            clip = spawn_decoder(
                &path,
                &sources,
                project_tb,
                seek_pts,
                source_in_pts,
                source_out_pts,
                speed,
            );
            last_pts = clock.pts();
            stalled_for = Duration::ZERO;
            seek_done = true;
        }

        // `audio_callback`'s body. The two branches are the rule before dce74cf and the
        // rule after it, so the same fixture runs under both.
        let _drained: usize = if old_clock || !gate.expects_audio() {
            // The same body on purpose: "the rule before dce74cf" and "the rule after it for a
            // stream that expects no audio" both emit what the master ring holds and count every
            // emitted frame as media time.
            master_ring.read(&mut output);
            emitted_frames += CALLBACK_FRAMES as u64;
            clock.advance_samples(CALLBACK_FRAMES);
            CALLBACK_FRAMES * 2
        } else if !gate.may_advance_clock() {
            output.fill(0.0);
            emitted_frames += CALLBACK_FRAMES as u64;
            0
        } else {
            let samples = master_ring.read(&mut output);
            emitted_frames += CALLBACK_FRAMES as u64;
            clock.advance_samples(samples / 2);
            samples
        };

        let pts = clock.pts();
        if pts > last_pts {
            heard_frames += ((pts - last_pts) * 48_000 / TB) as u64;
            last_pts = pts;
            stalled_for = Duration::ZERO;
        } else {
            stalled_for += CALLBACK_PERIOD;
        }

        if wall - last_report >= Duration::from_millis(250) {
            last_report = wall;
            let source_available: usize = sources
                .lock()
                .unwrap()
                .iter()
                .map(|ring| ring.available_read())
                .sum();
            println!(
                "wall {:>6} ms  media {:>8.3} s  master {:>6} samples  source ring {:>6} \
                 samples  gate primed={} expects={} heard={:.3} s",
                wall.as_millis(),
                pts as f64 / TB as f64,
                master_ring.available_read(),
                source_available,
                gate.is_primed(),
                gate.expects_audio(),
                heard_frames as f64 / 48_000.0
            );
        }

        if pts >= clip_end_pts && clip_end_heard_at.is_none() {
            clip_end_heard_at = Some(wall);
            println!(
                "\n--- clock passed the clip end (media {:.3} s) at wall {:.3} s; the app keeps \
                 playing at this point either way ---",
                pts as f64 / TB as f64,
                wall.as_secs_f64()
            );
        }

        if old_clock && pts >= clip_end_pts + 2 * TB {
            stop_reason = format!(
                "clock ran {} s past the clip end and kept going: media {:.3} s at wall {:.3} s \
                 although the last real sample was at {:.3} s, because every emitted frame \
                 counted as media time ({} frames = {:.3} s). Before dce74cf this is how \
                 playback ended: the picture kept moving through silence, and at the end of the \
                 timeline `advance_playhead` wrapped it to frame 0. `heard` below is clock time, \
                 not audible time.",
                2,
                pts as f64 / TB as f64,
                wall.as_secs_f64(),
                clip_end_pts as f64 / TB as f64,
                emitted_frames,
                emitted_frames as f64 / 48_000.0,
            );
            break;
        }

        if heard_frames > 48_000 && stalled_for >= Duration::from_millis(2_000) {
            let source_available: usize = sources
                .lock()
                .unwrap()
                .iter()
                .map(|ring| ring.available_read())
                .sum();
            stop_reason = format!(
                "CLOCK STOPPED at media {:.3} s, wall {:.3} s, after {:.3} s of audio was \
                 heard: {} ms with no advance, and it is {:.3} s short of the clip end at \
                 media {:.3} s. Master ring {} sample(s), source ring(s) {} sample(s), gate \
                 primed={} expects_audio={}. Nothing here asked for a pause: with \
                 `playing` still true the app would draw the same frame forever.",
                pts as f64 / TB as f64,
                wall.as_secs_f64(),
                heard_frames as f64 / 48_000.0,
                stalled_for.as_millis(),
                (clip_end_pts - pts) as f64 / TB as f64,
                clip_end_pts as f64 / TB as f64,
                master_ring.available_read(),
                source_available,
                gate.is_primed(),
                gate.expects_audio()
            );
            break;
        }
        if wall > max_wall {
            stop_reason = format!(
                "timed out at wall {:.1} s with the clock at media {:.3} s (never stalled for \
                 2 s), heard {:.3} s",
                wall.as_secs_f64(),
                pts as f64 / TB as f64,
                heard_frames as f64 / 48_000.0
            );
            break;
        }
        std::thread::sleep(CALLBACK_PERIOD);
    }

    println!("\nverdict: {stop_reason}");
    println!(
        "decoder shutdown flag set: {} (the app sets it only when the clip stops being active \
         or playback pauses)",
        clip.shutdown.load(Ordering::Relaxed)
    );
}

/// What `stop_audio_decoder` does: flag the thread and take the ring out of the mixer list
/// so the renderer can no longer read it.
fn stop_decoder(clip: ClipAudio, sources: &MixerBusList) {
    clip.shutdown.store(true, Ordering::Relaxed);
    let ring_ptr = Arc::as_ptr(&clip.ring);
    sources
        .lock()
        .unwrap()
        .retain(|ring| Arc::as_ptr(ring) != ring_ptr);
}

/// Registers a clip's ring in the mixer list and starts its decoder thread the way the
/// preview does it, including the seek pair handed to the new thread.
fn spawn_decoder(
    path: &Path,
    sources: &MixerBusList,
    project_tb: Rational,
    timeline_pts: i64,
    source_in_pts: i64,
    source_out_pts: i64,
    speed: f32,
) -> ClipAudio {
    let ring = AudioRingBuffer::new(SOURCE_RING_SAMPLES);
    let shutdown = Arc::new(AtomicBool::new(false));
    // query_active: source_pts = (query_pts - pts_in) * speed + source_in, with pts_in 0.
    let source_pts = speed_scale_pts(timeline_pts, speed) + source_in_pts;
    let seek = Arc::new(Mutex::new(Some((source_pts, timeline_pts))));

    sources.lock().unwrap().push(Arc::clone(&ring));

    let ring_dec = Arc::clone(&ring);
    let shutdown_dec = Arc::clone(&shutdown);
    let seek_dec = Arc::clone(&seek);
    let path_dec = path.to_path_buf();
    std::thread::spawn(move || {
        match AudioDecoder::new(
            &path_dec,
            ring_dec,
            project_tb,
            shutdown_dec,
            seek_dec,
            1.0,   // volume
            0.0,   // pan
            false, // muted
            0,     // fade in
            0,     // fade out
            speed,
            0.0, // pitch
            source_in_pts,
            source_out_pts,
        ) {
            Ok(decoder) => decoder.run(),
            Err(e) => log::error!("[audio] Failed to open decoder for {path_dec:?}: {e:?}"),
        }
    });

    ClipAudio { shutdown, ring }
}
