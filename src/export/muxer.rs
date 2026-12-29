use crate::export::ffi::muxer_ffi::*;
use crate::export::job::ExportJob;
use crate::export::video_encoder::VideoEncoderBackend;
use crate::io::ffi::avformat::{avformat_get_stream, avstream_get_time_base, AVFormatContext};
use crate::io::ffi::avutil::{av_packet_set_stream_index, AVPacket, AVRational};
use std::ffi::CString;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

/// How long the teardown waits for the muxer lock before calling the container unusable.
///
/// The two calls that reach the muxer after the workers have stopped - the packet count and
/// the trailer - used to take the lock with `lock().unwrap()`, which is unbounded and panics
/// on poison. Both matter in the same situation: whoever holds the lock is a thread inside
/// `av_interleaved_write_frame`, i.e. the FFmpeg call that is also where a wedged encoder
/// sits. Waiting on that forever is the same "Cancelling... with no ending" the worker grace
/// was added for, and panicking on poison would take the dispatch thread with it.
///
/// Thirty seconds matches the GPU wait in [`crate::export::gpu_wait`]: a container write that
/// has not returned by then is not about to, and it is a whole order of magnitude past the
/// 10 s worker grace that means this lock is normally free before it is asked for.
const MUXER_LOCK_WAIT: Duration = Duration::from_secs(30);

/// How often [`Muxer::reserve`] retries the lock while its deadline has not passed.
///
/// One call per interval, so a thread that is inside a write is not hammered with lock
/// attempts, and a lock that frees is seen within a few milliseconds.
const MUXER_LOCK_POLL: Duration = Duration::from_millis(2);

pub struct Muxer {
    inner: Mutex<MuxerInner>,
}

struct MuxerInner {
    ctx: *mut AVFormatContext,
    video_stream_idx: i32,
    audio_stream_idx: i32,
    video_tb: AVRational,
    audio_tb: AVRational,
    finalised: bool,
    video_packets_written: usize,
    audio_packets_written: usize,
}

unsafe impl Send for Muxer {}
unsafe impl Sync for Muxer {}

impl Muxer {
    /// Open the container for writing at `output`.
    ///
    /// The path is a parameter rather than `job.output_path` because an export is
    /// not written where the user asked for it until it is finished: the engine
    /// stages it at `<stem>.incomplete<ext>` and renames it only after the trailer
    /// was written, so a killed, crashed or device-lost process never leaves a new
    /// file at the requested path. See
    /// [`crate::export::engine::ExportEngine::start`].
    pub fn open(
        job: &ExportJob,
        output: &Path,
        video_encoder: &VideoEncoderBackend,
        audio_encoder: &crate::export::audio_encoder::AudioMuxEncoder,
        video_tb: AVRational,
        audio_tb: AVRational,
    ) -> Result<Self, MuxError> {
        unsafe {
            let mut ctx: *mut AVFormatContext = std::ptr::null_mut();
            let format_name = CString::new(job.container.format_name()).unwrap();
            let output_path = output_path_arg(output)?;

            let ret = avformat_alloc_output_context2(
                &mut ctx,
                std::ptr::null(),
                format_name.as_ptr(),
                output_path.as_ptr(),
            );
            if ret < 0 {
                return Err(MuxError::AllocContext);
            }

            let v_stream = avformat_new_stream(ctx, std::ptr::null());
            if v_stream.is_null() {
                return Err(MuxError::AddStream);
            }
            let v_par = avstream_get_codecpar_mut(v_stream);
            avcodec_parameters_from_context(v_par, video_encoder.codec_ctx());
            // P1.7 — restate the colour description on the stream itself.
            //
            // On the FFmpeg CPU path `avcodec_parameters_from_context` has already
            // copied these from the live encoder context, so this is a no-op. On the
            // NVENC path the context is `param_enc` — a parameter-only vendor
            // encoder context that never sees a frame — and the bitstream comes
            // from NVENC, so the container element is the only place the colour
            // description can land. Writing it unconditionally keeps the two
            // paths byte-identical in
            // the `colr` box / Matroska colour element.
            let color = &job.output_color;
            avcodecpar_set_color_space(v_par, color.av_color_space());
            avcodecpar_set_color_range(v_par, color.av_color_range());
            avcodecpar_set_color_trc(v_par, color.av_color_trc());
            avcodecpar_set_color_primaries(v_par, color.av_color_primaries());
            avcodecpar_set_chroma_location(v_par, 1); // AVCHROMA_LOC_LEFT

            // P1.7 — HDR10 static metadata on the stream, before write_header.
            //
            // This is what produces the mp4 `mdcv` / `clli` boxes (and the
            // Matroska colour elements).  Needed in ADDITION to the encoder-side
            // SEI: on the NVENC path the bitstream never passes through
            // libavcodec, so the container is the only place the grade can be
            // recorded, and container boxes also survive a stream copy that would
            // drop bitstream SEI.
            if let Some(hdr) = job.hdr10.as_ref() {
                let ret = avcodecpar_set_hdr10_metadata(
                    v_par,
                    hdr.primaries.as_ptr(),
                    hdr.white_point.as_ptr(),
                    hdr.min_luminance,
                    hdr.max_luminance,
                    hdr.max_cll,
                    hdr.max_fall,
                );
                if ret < 0 {
                    log::warn!(
                        "[muxer] failed to attach HDR10 static metadata to the video \
                         stream — the container will carry no mdcv/clli boxes"
                    );
                }
            }

            avstream_set_time_base(v_stream, video_tb);
            let video_stream_idx = av_stream_get_index(v_stream);

            let a_stream = avformat_new_stream(ctx, std::ptr::null());
            if a_stream.is_null() {
                return Err(MuxError::AddStream);
            }
            avcodec_parameters_from_context(
                avstream_get_codecpar_mut(a_stream),
                audio_encoder.codec_ctx(),
            );
            avstream_set_time_base(a_stream, audio_tb);
            let audio_stream_idx = av_stream_get_index(a_stream);

            let ret = avformat_open_output_pb(ctx, output_path.as_ptr(), AVIO_FLAG_WRITE);
            if ret < 0 {
                return Err(MuxError::OpenFile("Failed to open avio".into()));
            }

            let ret = crate::export::ffi::muxer_ffi::avformat_write_header_shim(
                ctx,
                std::ptr::null_mut(),
            );
            if ret < 0 {
                // Nothing will own `ctx` from here (the `Muxer` is never built, so
                // `MuxerInner::drop` never runs), and an unclosed handle would leave
                // a zero-byte file LOCKED at the path the user asked for.
                avformat_close_output_pb(ctx);
                return Err(MuxError::WriteHeader(format!(
                    "Failed to write header: error {}",
                    ret
                )));
            }

            if job.container == crate::export::job::Container::Mp4 {
                use crate::export::ffi::encoder_ffi::av_opt_set;
                let key = CString::new("movflags").unwrap();
                let val = CString::new("faststart").unwrap();
                av_opt_set(ctx as *mut std::ffi::c_void, key.as_ptr(), val.as_ptr(), 1);
            }

            Ok(Self {
                inner: Mutex::new(MuxerInner {
                    ctx,
                    video_stream_idx,
                    audio_stream_idx,
                    video_tb,
                    audio_tb,
                    finalised: false,
                    video_packets_written: 0,
                    audio_packets_written: 0,
                }),
            })
        }
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn write_packet(&self, pkt: *mut AVPacket, is_video: bool) -> Result<(), MuxError> {
        // SAFETY: callers pass AVPacket pointers produced by the active encoder.
        // This wrapper only stamps stream/timebase metadata before handing the
        // packet back to FFmpeg's muxer.
        //
        // The lock here is deliberately left as it was. Two things differ from the teardown
        // path above: the wait is the worker's own, and a worker that has to wait for a
        // container write is not writing, which the export's worker grace already accounts
        // for; and the panic on poison is the behaviour that is wanted, because a panic
        // inside a write may have left FFmpeg's context in a state where the next write
        // corrupts the file, and a worker that panics fails the export before anything is
        // committed. The teardown panicking would instead lose the ending itself.
        let mut inner = self.inner.lock().unwrap();
        if inner.finalised {
            return Err(MuxError::Write("Cannot write to finalized muxer".into()));
        }
        unsafe {
            let stream_idx = if is_video {
                inner.video_stream_idx
            } else {
                inner.audio_stream_idx
            };
            av_packet_set_stream_index(pkt, stream_idx);

            let src_tb = if is_video {
                inner.video_tb
            } else {
                inner.audio_tb
            };
            let stream = avformat_get_stream(inner.ctx, stream_idx as std::ffi::c_uint);
            let dst_tb = avstream_get_time_base(stream);
            av_packet_rescale_ts(pkt, src_tb, dst_tb);

            let ret = av_interleaved_write_frame(inner.ctx, pkt);
            if ret < 0 {
                return Err(MuxError::Write(format!("Write frame failed: {}", ret)));
            }

            if is_video {
                inner.video_packets_written += 1;
            } else {
                inner.audio_packets_written += 1;
            }
        }
        Ok(())
    }

    /// Thread-safe synchronous finalisation through shared Arc reference.
    ///
    /// Bounded by [`MUXER_LOCK_WAIT`]; a `MuxError::Lock` means the trailer was not written
    /// and nobody may treat the file as an export.
    pub fn finalise_sync(&self) -> Result<(), MuxError> {
        self.finalise_within(MUXER_LOCK_WAIT)
    }

    /// [`Self::finalise_sync`] with the lock wait chosen by the caller.
    ///
    /// The split exists so a test can show the bound firing in milliseconds rather than
    /// waiting for the policy value to expire, which is the only way to prove the wait is
    /// actually bounded instead of merely written down as bounded.
    fn finalise_within(&self, lock_wait: Duration) -> Result<(), MuxError> {
        let mut inner = reserve_lock(&self.inner, lock_wait, "closed")?;
        if inner.finalised {
            return Ok(());
        }
        inner.finalised = true;
        unsafe {
            let ret = av_write_trailer(inner.ctx);
            // `avformat_free_context` frees the context and its streams but leaves
            // `pb` to the caller who opened it -- and that caller is `open` above.
            // Without this the file stays open for the life of the process, which
            // on Windows means ERROR_SHARING_VIOLATION for anything that tries to
            // rename or delete an export it just finished: an unfinished export
            // cannot be moved aside, and a leftover file cannot be cleaned up.
            avformat_close_output_pb(inner.ctx);
            avformat_free_context(inner.ctx);
            inner.ctx = std::ptr::null_mut();
            if ret < 0 {
                return Err(MuxError::Trailer(format!("Write trailer failed: {}", ret)));
            }
        }
        Ok(())
    }

    pub fn finalise(self) -> Result<(), MuxError> {
        self.finalise_sync()
    }

    /// Returns the count of (video_packets, audio_packets) written to the container.
    ///
    /// `Err` means the count could not be read, which the export treats as "this container is
    /// not known good" rather than as "zero packets": the second one still has a trailer to
    /// write, the first one has no readable state at all. See `finalise_container`.
    pub fn packet_stats(&self) -> Result<(usize, usize), MuxError> {
        self.packet_stats_within(MUXER_LOCK_WAIT)
    }

    /// [`Self::packet_stats`] with the lock wait chosen by the caller; see
    /// [`Self::finalise_within`] for why that is a parameter at all.
    fn packet_stats_within(&self, lock_wait: Duration) -> Result<(usize, usize), MuxError> {
        let inner = reserve_lock(&self.inner, lock_wait, "counted")?;
        Ok((inner.video_packets_written, inner.audio_packets_written))
    }
}

/// Take a mutex within `bound`, refusing it rather than queueing behind it forever.
///
/// This is the muxer's lock policy, and it exists because the two teardown reads - the packet
/// count and the trailer - used to be `lock().unwrap()`. Neither is waiting for a healthy
/// writer: the coordinator only reaches the container once every worker has come back, and the
/// case where one did not is the branch that skips it. What they could wait on is a guard that
/// will never be released, and `lock()` answers that in the one way the export cannot use - a
/// panic on the thread whose whole job is reporting what went wrong, leaving an export with no
/// ending at all and a `Muxer` that can never be closed.
///
/// Poison from a panic that has already unwound is recovered rather than propagated. For
/// `MuxerInner` that is the sound choice: its fields are a pointer this type owns and must
/// close, plus counters and a flag whose only reader describes the outcome. The alternative is
/// leaking an `AVFormatContext` with a file handle open inside it, which on Windows means the
/// staging file can never be removed.
///
/// `what` completes "the container cannot be ..." so the message names the call that gave up.
fn reserve_lock<'a, T>(
    lock: &'a Mutex<T>,
    bound: Duration,
    what: &str,
) -> Result<MutexGuard<'a, T>, MuxError> {
    let deadline = Instant::now() + bound;
    loop {
        match lock.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(poisoned)) => {
                log::error!(
                    "[export] the muxer lock was poisoned by an earlier panic; taking it anyway \
                     so the container can be {what}"
                );
                return Ok(poisoned.into_inner());
            }
            // A panic that is still unwinding inside the guard shows up here rather than as a
            // third kind of failure: `std` only poisons a lock once the guard is let go. That
            // holder is covered by the bound below, which is the right answer anyway - nothing
            // may be written to the container while another thread is inside it.
            Err(TryLockError::WouldBlock) => {}
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(MuxError::Lock(format!(
                "another thread still holds the muxer lock after {bound:?}, so the container \
                 cannot be {what}"
            )));
        }
        std::thread::sleep(MUXER_LOCK_POLL.min(deadline - now));
    }
}

/// The output path in the one form FFmpeg's C API accepts.
///
/// FFmpeg takes `*const c_char`, so a path that is not valid UTF-8 or that carries an
/// interior NUL cannot be handed over at all, and this says so as an error. It used to
/// `unwrap` instead, and [`crate::export::engine::ExportEngine::start`] runs on the app's
/// own thread (`start_export` in `ui/src/app.rs`), so one bad path took the window down
/// instead of closing the Export window with a message like every other open failure.
fn output_path_arg(output: &Path) -> Result<CString, MuxError> {
    let text = output.to_str().ok_or_else(|| {
        MuxError::OpenFile(format!(
            "cannot write to {output:?}: the path is not valid UTF-8"
        ))
    })?;
    CString::new(text)
        .map_err(|_| MuxError::OpenFile(format!("cannot write to {output:?}: invalid path")))
}

impl Drop for MuxerInner {
    fn drop(&mut self) {
        if !self.finalised && !self.ctx.is_null() {
            unsafe {
                let _ = av_write_trailer(self.ctx);
                // Same reason as in `finalise_sync`: dropping the context does not
                // close the handle, and a dropped-but-still-locked file is worse
                // than no file at all.
                avformat_close_output_pb(self.ctx);
                avformat_free_context(self.ctx);
                self.ctx = std::ptr::null_mut();
            }
        }
    }
}

#[derive(Debug)]
pub enum MuxError {
    AllocContext,
    AddStream,
    OpenFile(String),
    WriteHeader(String),
    Write(String),
    Trailer(String),
    /// The container could not be reached at all: another thread still held its lock when the
    /// bound expired. Distinct from [`MuxError::Trailer`], which means FFmpeg was reached and
    /// refused - this one means nothing was read or written, and that no part of the file may be
    /// treated as finished.
    Lock(String),
}

#[cfg(test)]
mod tests {
    use super::{output_path_arg, reserve_lock, MuxError};
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    /// How long a test will wait for a lock before calling it refused.
    ///
    /// The production bound is [`super::MUXER_LOCK_WAIT`], and no test should spend that. What is
    /// under test here is that the wait is honoured at all, which a short bound shows in
    /// milliseconds and a long one shows only by hanging.
    const TEST_BOUND: Duration = Duration::from_millis(50);

    /// How long a test waits for another thread to reach a point, rather than assume it did.
    const HANDSHAKE: Duration = Duration::from_secs(2);

    /// A lock held by another thread for `hold`, or until the returned sender is dropped or
    /// signalled, whichever comes first.
    ///
    /// This is the state the teardown can find the muxer in: whoever holds that lock is inside an
    /// FFmpeg call that may not come back. A thread parked on a guard is the only way to get
    /// there without putting a fault hook in the production path.
    ///
    /// The `holding` handshake is not ceremony - without it the test would measure a race at the
    /// start rather than the bound.
    fn held_lock(hold: Duration) -> (Arc<Mutex<()>>, mpsc::Sender<()>) {
        let lock = Arc::new(Mutex::new(()));
        let (holding_tx, holding_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = Arc::clone(&lock);
        std::thread::Builder::new()
            .name("muxer-lock-holder".into())
            .spawn(move || {
                let guard = holder
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let _ = holding_tx.send(());
                let _ = release_rx.recv_timeout(hold);
                drop(guard);
            })
            .expect("spawn the lock holder");
        holding_rx
            .recv_timeout(HANDSHAKE)
            .expect("the holder should have taken the lock");
        (lock, release_tx)
    }

    /// The case `lock().unwrap()` could never survive: a lock held by a thread that is not coming
    /// back, on a thread whose whole job is reporting how the export ended. It must cost one
    /// bound and produce an error the export can show, not a park and not a panic.
    ///
    /// The call is made from a helper thread with a deadline of its own, because the assertion is
    /// about how long the wait lasted: run on the test thread, a bound that had been removed would
    /// hang the suite rather than fail this test.
    #[test]
    fn a_lock_still_held_when_the_bound_expires_is_refused() {
        // Long enough that the holder is still in the lock when the bound expires, short enough
        // that a test which has already failed cannot leave the suite waiting on it.
        let (lock, release) = held_lock(TEST_BOUND * 4);
        let (result_tx, result_rx) = mpsc::channel();
        let started = Instant::now();
        let helper = std::thread::Builder::new()
            .name("muxer-lock-bound-under-test".into())
            .spawn(move || {
                let outcome = reserve_lock(&lock, TEST_BOUND, "closed").map(drop);
                let _ = result_tx.send(outcome);
            })
            .expect("spawn the reservation thread");

        let outcome = match result_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(outcome) => outcome,
            Err(error) => {
                drop(release);
                let _ = result_rx.recv_timeout(HANDSHAKE);
                let _ = helper.join();
                panic!(
                    "`reserve_lock` had still not given up {:?} after a bound of {TEST_BOUND:?} \
                     ({error}) - the wait is unbounded again, which is the bug this exists to \
                     keep out",
                    started.elapsed()
                )
            }
        };
        let elapsed = started.elapsed();

        let error = match outcome {
            Ok(()) => panic!("a lock another thread refuses to release cannot be taken"),
            Err(error) => error,
        };
        assert!(
            matches!(error, MuxError::Lock(_)),
            "a lock that was never reached is not a trailer failure: {error:?}"
        );
        let message = format!("{error:?}");
        assert!(
            message.contains("still holds the muxer lock") && message.contains("closed"),
            "the message should say what was waited for and which call gave up: {message}"
        );
        assert!(
            elapsed >= TEST_BOUND,
            "the bound is a wait, not an immediate refusal: {elapsed:?}"
        );
        assert!(
            elapsed < TEST_BOUND * 20,
            "and it is the bound that ended the wait, not the 30 s it would have been prepared \
             to spend: {elapsed:?}"
        );
        drop(release);
        helper
            .join()
            .expect("the reservation thread should be out of the way by now");
    }

    /// The control for the test above: a lock that frees inside the bound is taken, so the
    /// refusal is about the deadline and not about this being a single try that gives up at the
    /// first `WouldBlock`. Without this, "refused after 50 ms" and "never retried" look the same.
    #[test]
    fn a_lock_that_frees_inside_the_bound_is_taken() {
        let (lock, release) = held_lock(TEST_BOUND / 4);
        let started = Instant::now();
        let guard = match reserve_lock(&lock, TEST_BOUND, "closed") {
            Ok(guard) => guard,
            Err(error) => panic!(
                "the holder lets go after {:?}, well inside the bound: {error:?}",
                TEST_BOUND / 4
            ),
        };
        let elapsed = started.elapsed();
        assert!(
            elapsed >= TEST_BOUND / 8,
            "the holder was still in the lock when this started, so the retry loop had to run: \
             {elapsed:?}"
        );
        drop(guard);
        drop(release);
    }

    /// A panic that has already unwound out of the muxer leaves the lock poisoned. Propagating
    /// that, which is what `lock().unwrap()` does, panics on the reporting thread and leaves the
    /// `AVFormatContext` - and the file handle inside it - alive for the life of the process. On
    /// Windows that is a staging file that can never be renamed or deleted.
    #[test]
    fn a_lock_poisoned_by_a_finished_panic_is_taken_anyway() {
        let lock = Arc::new(Mutex::new(()));
        let holder = Arc::clone(&lock);
        let panicked = std::thread::Builder::new()
            .name("muxer-panicking-holder".into())
            .spawn(move || {
                let _guard = holder
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                panic!("a worker died inside a container write");
            })
            .expect("spawn the panicking holder")
            .join()
            .is_err();

        assert!(panicked, "the setup must actually panic to poison anything");
        assert!(
            lock.is_poisoned(),
            "a panic while the guard was held must poison it, or this tests nothing"
        );

        let guard = match reserve_lock(&lock, TEST_BOUND, "closed") {
            Ok(guard) => guard,
            Err(error) => panic!(
                "the panic is over and the guarded state is intact, so the container still has \
                 to be closable: {error:?}"
            ),
        };
        drop(guard);
    }

    /// The path an export can actually be given.
    #[test]
    fn an_ordinary_path_becomes_one_nul_terminated_string() {
        let arg = output_path_arg(std::path::Path::new("out/export.mp4")).expect("a plain path");
        assert_eq!(
            arg.to_bytes(),
            b"out/export.mp4",
            "FFmpeg is handed the path itself, not a quoting of it"
        );
    }

    /// The case the `unwrap` used to panic on: a NUL is where the C string ends, so a
    /// path carrying one cannot be passed on, and `PathBuf` will happily hold it.
    #[test]
    fn a_path_carrying_a_nul_is_refused_rather_than_panicking() {
        let with_nul = std::path::PathBuf::from("out/ex\0rt.mp4");
        let error = output_path_arg(&with_nul)
            .expect_err("a path with an interior NUL cannot become a C string");
        assert!(
            format!("{error:?}").contains("invalid path"),
            "the export should say which path it refused: {error:?}"
        );
    }

    /// The other half, on the only platform that ships: a lone surrogate is a legal
    /// Windows file name and has no UTF-8 form, which is what `to_str` reports.
    #[cfg(windows)]
    #[test]
    fn a_path_that_is_not_valid_utf8_is_refused_rather_than_panicking() {
        use std::os::windows::ffi::OsStringExt;
        let name = std::ffi::OsString::from_wide(&[u16::from(b'a'), 0xD800, u16::from(b'b')]);
        let error = output_path_arg(std::path::Path::new(&name))
            .expect_err("a lone surrogate has no UTF-8 form");
        assert!(
            format!("{error:?}").contains("not valid UTF-8"),
            "the export should say what is wrong with the path: {error:?}"
        );
    }
}
