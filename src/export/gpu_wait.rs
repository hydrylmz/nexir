// src/export/gpu_wait.rs
//
// The export's waits on the GPU: one bounded loop, one completion signal per kind of
// work, and a reason when either of them fails.
//
// WHY THIS FILE EXISTS. The export used to wait with
// `Device::poll(Maintain::WaitForSubmissionIndex)` and, for a buffer map, an
// unbounded `Receiver::recv` behind it. Both were worse than unbounded, because
// neither of them told the truth about what had finished. `wgpu-core` throws away the
// timeout its own fence wait reports (`wgpu-core-0.19.4/src/device/resource.rs:331-338`
// discards the `bool` from `Device::wait` and then sets `last_done_index =
// index_to_wait_for`), so after `CLEANUP_WAIT_MS` — 5 s, `device/mod.rs:36` — the
// submission counted as complete whether the GPU had run it or not. What that produced
// was not a hang and not an error: it was a `Result::Ok`. The map callback fired `Ok`
// and the CPU read a staging buffer that was still being written; the NVENC hand-off
// handed the encoder a texture the GPU was still writing. A GPU that fell behind by
// more than 5 s put a torn frame in the output file, and the export reported success.
//
// What replaced it never claims more than it knows. The signal is the callback `wgpu`
// was always going to call — the map callback for a buffer, the submitted-work closure
// for a submission — and it only ever arrives from a maintain that saw the fence pass
// the work in question. The bound is this file's own, so a wait that expires is a
// failure the user sees instead of a frame nobody checked.
//
// WHAT STILL WAITS ON THE INDEX, deliberately. `WaitForSubmissionIndex` survives at
// `src/io/interop_decode.rs`'s read-after-write guard on the import decode path, which is
// a different thread and a different hot loop and needs an import throughput measurement
// of its own before it moves; at `src/render/gpu_timer.rs` and the sites in
// `src/bin/bench.rs`, where the blocking poll is the thing being measured rather than a
// correctness hazard; and in `src/tests/*`, where a test reading its own result is allowed
// to wait for it. The export paths are the ones that had a user-visible file to corrupt.
//
// ONE LIMIT WORTH KNOWING, because it bounds what this file guarantees. The lie lives in
// `Device::maintain`, not in the caller: `resource.rs:322-338` takes `CLEANUP_WAIT_MS` as
// the timeout for *any* waiting maintain — `Wait` included, not only
// `WaitForSubmissionIndex` — discards the `bool` it returns, and passes
// `index_to_wait_for` to `triage_submissions` regardless. So a blocking poll performed by
// *another thread on the same device* can still retire the export's submissions after 5 s
// of GPU stall and fire this file's callbacks with a success the GPU never delivered. In
// the app that thread exists: the eyedropper and chroma-key colour picks
// (`ui/src/app.rs:796,801,2533,2537`) call `poll(Maintain::Wait)` on the shared device.
// What this file can promise is therefore about its own waits — they never claim more than
// a callback proves, and they end — and not about the device as a whole. Removing the
// blocking waits from the colour-pick path is the obvious follow-up and is deliberately
// not part of this change: a colour pick has no file to corrupt, and failing one silently
// would be its own regression.

use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use crate::render::device::GpuDevice;

/// Longest the export thread waits for one piece of GPU work before failing.
///
/// **A policy number, with its anchors on the record.** Three measured facts frame it.
/// A healthy frame through the export's GPU path takes about 15 ms — `bench --export`
/// reports the real `ExportEngine` at 66.9 FPS on 4K30, the reading quoted at the top of
/// `src/export/readback.rs` — and the readback this wait guards measures 1.4 ms per
/// 1080p frame and 5.3 ms per 4K frame on this machine (the "old poll" column of the
/// table in `docs/plans/00-project-status.md`). `wgpu`'s own fence wait gives up after
/// 5 000 ms (`CLEANUP_WAIT_MS`, `wgpu-core-0.19.4/src/device/mod.rs:36`). 30 s is 2 000
/// times the frame, 5 600 times the readback, and 6 times `wgpu`'s timeout, so a
/// slow-but-healthy frame — a large canvas, WARP instead of a GPU, a driver busy with
/// something else — is never what fails an export here. A genuinely wedged GPU does not
/// normally reach the bound either: Windows resets the device after roughly 2 s (TDR),
/// and the wait reports a recorded loss as soon as it sees one. The bound is for the case
/// in between — a fence that never signals and never resets — which this repository has
/// never reproduced and cannot test against; see [the module documentation] for what is
/// tested instead.
///
/// [the module documentation]: crate::export::gpu_wait
///
/// It applies to both waits the export performs: reading a frame back
/// ([`map_slice_and_wait`]) and handing one to NVENC ([`wait_for_submitted_work`]).
pub const GPU_WAIT: Duration = Duration::from_secs(30);

/// Pause between two non-blocking polls inside [`bounded_wait`].
///
/// Deliberately not a spin: `Maintain::Poll` walks the device's lifetime tracker, and
/// calling it as fast as possible would burn a core on the thread that is supposed to
/// be preparing the next frame. It is not coarse either, because the pause is also the
/// granularity at which a finished frame is noticed: measured at 2 ms this wait cost
/// 1.0 ms per 1080p frame and 1.7 ms per 4K frame, on copies that take 1.4 ms and 5.3 ms
/// — a third of the readback, for nothing. At 250 µs the added latency is inside the
/// noise of the copy itself, and the polls a waiting thread performs, ~4 000/s at
/// worst, cost less than the `Instant::now()` that bounds them.
///
/// Windows timer resolution floors the actual pause above the nominal value, which is
/// why the honest number for this is the measurement and not the constant.
const GPU_WAIT_PACING: Duration = Duration::from_micros(250);

/// Why a bounded GPU wait stopped without the work completing.
#[derive(Debug)]
pub enum GpuWaitError {
    /// The limit elapsed with no result. Nothing reads the buffer or texture after
    /// this; a callback that arrives later finds its receiver gone and says so in a
    /// `warn`, which is the only trace it leaves.
    TimedOut { waited: Duration, limit: Duration },
    /// [`GpuDevice::is_lost`] became true while waiting. The recorded reason is kept,
    /// because [`crate::render::device::is_device_lost_text`] reads it and that is what
    /// lets `engine.rs`'s `describe_failure` tell the user their driver reset rather
    /// than reporting a mystery failure.
    DeviceLost(String),
    /// The map callback fired and said no. In `wgpu` 0.19 the reason is opaque —
    /// `BufferAsyncError` is a unit struct with a fixed message
    /// (`wgpu-0.19.4/src/lib.rs:2859-2868`) — so a loss that reaches this point instead
    /// of the loss flag looks like any other failed map.
    MapFailed(String),
    /// The callback's sender disappeared without producing a result, which only happens
    /// if `wgpu` drops a closure it was holding without calling it — the device
    /// teardown path.
    CallbackLost,
}

impl std::fmt::Display for GpuWaitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimedOut { waited, limit } => write!(
                f,
                "the GPU did not signal the work within {limit:?} (waited {waited:?})"
            ),
            Self::DeviceLost(reason) => {
                write!(
                    f,
                    "the graphics device was lost during the export: {reason}"
                )
            }
            Self::MapFailed(reason) => {
                write!(f, "the frame readback buffer failed to map: {reason}")
            }
            Self::CallbackLost => {
                write!(f, "the GPU callback was dropped without a result")
            }
        }
    }
}

impl std::error::Error for GpuWaitError {}

/// Block until `rx` yields something, driving the device with `drive` in between.
///
/// **This loop is the whole bound.** `drive` performs one `Maintain::Poll`, which
/// `wgpu` documents as a non-blocking check of the device
/// (`wgpu-types-0.19.2/src/lib.rs:4296`), so nothing here blocks except the pacing
/// sleep and the only thing that can end the loop besides the result is `limit`.
///
/// `drive` is a parameter rather than a call to [`wgpu::Device::poll`] so that the
/// bound has a test at all. Proving a limit is honoured needs a producer that never
/// produces, and the real one only stops producing when a driver wedges — which has
/// never happened here, and cannot be conjured without a fault hook in the production
/// path, which would be a worse addition than the bug. A driver that does nothing
/// tests exactly what was added: the loop, the deadline, and the ordering. The tests
/// beside [`map_slice_and_wait`] and in `src/tests/gpu_wait.rs` cover the two halves
/// that need real hardware: that a real `Maintain::Poll` delivers the real callbacks,
/// so healthy frames are never cut off.
fn bounded_wait<P, D>(rx: &Receiver<P>, limit: Duration, mut drive: D) -> Result<P, GpuWaitError>
where
    D: FnMut() -> Result<(), GpuWaitError>,
{
    let started = Instant::now();
    loop {
        // Poll first. A callback can only fire inside a maintain, so checking the
        // channel before the first poll would buy a guaranteed extra sleep on the path
        // where the GPU already finished — the normal case for the NVENC hand-off,
        // which waits on the oldest of several in-flight frames.
        drive()?;
        match rx.try_recv() {
            Ok(p) => return Ok(p),
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => return Err(GpuWaitError::CallbackLost),
        }
        let waited = started.elapsed();
        if waited >= limit {
            return Err(GpuWaitError::TimedOut { waited, limit });
        }
        std::thread::sleep(GPU_WAIT_PACING);
    }
}

/// One non-blocking maintain, plus the one thing the export needs to know afterwards.
///
/// The loss check is here because a wait is exactly where a reset shows up. Only the
/// shape of loss that reaches `wgpu`'s error sink sets the flag
/// (`src/render/device.rs:296-345`); `Queue::submit` and `Device::poll` report through
/// `handle_error_fatal`, which panics instead of returning
/// (`wgpu-0.19.4/src/backend/wgpu_core.rs:1420`), so a submit-shaped loss still arrives
/// as a panic whose wording `describe_failure` recognises — unchanged by this file, and
/// still the route most losses take. This check is for the loss the handler did record,
/// which would otherwise be reported as a timeout.
fn drive(device: &GpuDevice) -> Result<(), GpuWaitError> {
    device.device.poll(wgpu::Maintain::Poll);
    if device.is_lost() {
        return Err(GpuWaitError::DeviceLost(
            device
                .loss_reason()
                .unwrap_or_else(|| "no reason was recorded".to_string()),
        ));
    }
    Ok(())
}

/// Ask `wgpu` to tell us when everything submitted so far is finished.
///
/// The closure is the signal, and it is a true one. `wgpu-core` attaches it to the
/// newest live submission (`wgpu-core-0.19.4/src/device/life.rs:407-411`,
/// `add_work_done_closure`), and fires it only when that submission retires, which
/// `triage_submissions` decides from the fence value it was handed
/// (`life.rs:346-373`). Under `Maintain::Poll` that value comes from
/// `get_fence_value` — a read, not a wait — so the callback can only arrive once the
/// GPU has actually passed the work. If every submission has already retired, the
/// closure goes to a deferred bucket fired by the next maintain (`life.rs:412-415`),
/// which is also correct: retirement is prefix-monotonic, so an empty list means
/// nothing is in flight. **One caveat on "a true signal"**: the callback is only as honest
/// as the maintain that fires it, and a maintain is device-wide. If another thread on this
/// device performs a *blocking* poll and its fence wait times out, `wgpu-core` treats the
/// work as done anyway and fires this closure early — see the module documentation for the
/// one place in the app that still does that. Every poll this file performs is a
/// `Maintain::Poll`, so it never contributes to that itself.
///
/// Two things this trades away, both in the safe direction:
///
/// - If another thread submits between our `submit` and this call, the closure attaches
///   to that newer submission and arrives later than it strictly had to. Later is safe;
///   the whole point of the change is that early is not. In the app the export shares its
///   device with the preview renderer and with the eyedropper's colour-pick readbacks,
///   which are the other submitters; under `bench` and in the tests nothing else touches
///   it.
/// - It needs somebody to maintain the device, which [`wait_for_submitted_work`] does. A
///   closure registered and then waited on with a bare `recv` would hang, since `wgpu`
///   0.19 has no thread of its own to poll with.
pub fn record_submitted_work(device: &GpuDevice) -> WorkToken {
    let (tx, rx) = mpsc::channel();
    device.queue.on_submitted_work_done(move || {
        if tx.send(()).is_err() {
            log::warn!("[export] a submitted-work callback fired after its receiver was gone");
        }
    });
    WorkToken { rx }
}

/// The pending completion of one submission, as handed out by
/// [`record_submitted_work`].
pub struct WorkToken {
    rx: Receiver<()>,
}

/// Wait, with a bound, for the submission [`record_submitted_work`] was called after.
///
/// This replaces `poll(Maintain::WaitForSubmissionIndex(sid))` at the two NVENC
/// hand-off points in `renderer.rs`, where the GPU must not still be writing a texture
/// the encoder is about to read. The submission index could not be trusted — see the
/// file header — and this cannot be either, in the sense that neither can wait forever
/// for a GPU that never signals; the difference is that this one stops, and says so.
pub fn wait_for_submitted_work(
    token: &WorkToken,
    device: &GpuDevice,
    limit: Duration,
) -> Result<(), GpuWaitError> {
    bounded_wait(&token.rx, limit, || drive(device))
}

/// `map_async` on `slice`, then the bounded wait for that map's callback.
///
/// For a buffer the callback is a better signal than any submission number: it is per
/// buffer rather than per submission, so it cannot be satisfied by unrelated work in
/// the same submission finishing, and it carries a failure the submission index could
/// not report. `wgpu` fires it from a maintain once the fence has passed the last
/// submission that used that buffer (`wgpu-core-0.19.4/src/device/life.rs:178-208`:
/// `triage_mapped` then `handle_mapping`), and `device_poll` runs the collected
/// closures before returning (`device/global.rs:2118`).
pub fn map_slice_and_wait(
    device: &GpuDevice,
    slice: &wgpu::BufferSlice<'_>,
    limit: Duration,
) -> Result<(), GpuWaitError> {
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        if tx.send(result).is_err() {
            log::warn!("[export] a map callback fired after its receiver was gone");
        }
    });
    bounded_wait(&rx, limit, || drive(device))
        .and_then(|result| result.map_err(|e| GpuWaitError::MapFailed(e.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bound, tested at a scale a test can wait for.
    ///
    /// `GPU_WAIT` is a policy number (see its doc), not a fact about this function, so
    /// the tests pass their own limit: what is under test is that a limit is honoured,
    /// not where the project put it. Same reasoning as `engine.rs`'s `TEST_GRACE`
    /// standing in for `CANCELLED_WORKER_GRACE`.
    const TEST_LIMIT: Duration = Duration::from_millis(120);

    /// How much longer than `TEST_LIMIT` a wait may take before the bound is a lie.
    ///
    /// Generous on purpose: a scheduler can park this thread, and a test that fails
    /// because the machine hiccuped teaches nothing. It is still two orders of
    /// magnitude below `GPU_WAIT`, so it separates "stopped at the bound" from "waited
    /// for the GPU".
    const SLOP: Duration = Duration::from_millis(2_000);

    /// A driver that polls and never learns anything: the GPU that never signals,
    /// without a fault hook anywhere in the production path.
    fn no_gpu_progress() -> Result<(), GpuWaitError> {
        Ok(())
    }

    #[test]
    fn a_wait_that_never_gets_a_result_stops_at_its_limit() {
        let (_tx, rx) = mpsc::channel::<()>();
        let started = Instant::now();
        let outcome = bounded_wait(&rx, TEST_LIMIT, no_gpu_progress);
        let elapsed = started.elapsed();

        match outcome {
            Err(GpuWaitError::TimedOut { waited, limit }) => {
                assert_eq!(limit, TEST_LIMIT, "the limit reported is the one passed in");
                assert!(
                    waited >= TEST_LIMIT,
                    "reported a timeout after {waited:?}, before {TEST_LIMIT:?} had passed"
                );
            }
            other => panic!("expected a timeout from a GPU that never signals, got {other:?}"),
        }

        assert!(
            elapsed < TEST_LIMIT + SLOP,
            "the wait returned after {elapsed:?}; the bound is not holding the thread"
        );
    }

    /// The control for the test above. Without it, "the wait stopped" cannot be told
    /// apart from "the wait never succeeds".
    #[test]
    fn the_same_wait_returns_the_moment_a_result_arrives() {
        let (tx, rx) = mpsc::channel();
        let drives = std::cell::Cell::new(0usize);
        let started = Instant::now();
        // Not a `move` closure: `send` takes `&self`, so borrowing is enough and the
        // counter stays readable after the wait returns.
        let outcome = bounded_wait(&rx, GPU_WAIT, || {
            drives.set(drives.get() + 1);
            if drives.get() == 3 {
                let _ = tx.send(());
            }
            Ok(())
        });
        let elapsed = started.elapsed();

        outcome.expect("a delivered result is a success");
        assert!(
            elapsed < SLOP,
            "the result arrived after {elapsed:?}, so the bound would cut off healthy work"
        );
        assert_eq!(
            drives.get(),
            3,
            "the loop drives once per iteration, in order"
        );
    }

    #[test]
    fn a_dropped_callback_is_its_own_failure() {
        let (tx, rx) = mpsc::channel::<()>();
        drop(tx);
        let outcome = bounded_wait(&rx, TEST_LIMIT, no_gpu_progress);
        assert!(
            matches!(outcome, Err(GpuWaitError::CallbackLost)),
            "a channel with no sender left must not read as a GPU timeout: {outcome:?}"
        );
    }

    /// What the export does with these strings decides whether the user is told the
    /// truth about their driver, so the wording is pinned here rather than left to
    /// whatever the `Display` impl happens to say when someone reads a log.
    ///
    /// `is_device_lost_text` is the classifier `engine.rs`'s `describe_failure` runs
    /// over the message, and "Parent device is lost" is verbatim text this project has
    /// actually seen from `wgpu` (`src/render/device.rs`'s
    /// `the_observed_queue_submit_panic_text_is_a_lost_device`).
    #[test]
    fn a_recorded_loss_reads_as_a_loss_and_a_timeout_does_not() {
        use crate::render::device::is_device_lost_text;

        let lost = GpuWaitError::DeviceLost("Parent device is lost".to_string()).to_string();
        assert!(
            is_device_lost_text(&lost),
            "{lost:?} must reach the user as a lost device, not a mystery failure"
        );

        let timed_out = GpuWaitError::TimedOut {
            waited: TEST_LIMIT,
            limit: TEST_LIMIT,
        }
        .to_string();
        assert!(
            !is_device_lost_text(&timed_out),
            "{timed_out:?} is a wait that ran out, and must not be reported as a reset"
        );
    }

    /// The route the strings actually take: `engine.rs:587` formats the render error
    /// with `{:?}`, not `{}`, so the loss has to survive being wrapped twice — once in
    /// `RenderError::GpuTimeout`, once in `describe_failure`'s prefix — before
    /// `is_device_lost_text` sees it.
    #[test]
    fn a_loss_still_reads_as_a_loss_after_the_engine_wraps_it() {
        use crate::export::renderer::RenderError;
        use crate::render::device::is_device_lost_text;

        let inner = GpuWaitError::DeviceLost("Parent device is lost".to_string());
        let message = format!(
            "render_segment 0 failed: {:?}",
            RenderError::GpuTimeout(inner.to_string())
        );
        assert!(
            is_device_lost_text(&message),
            "{message:?} is what the engine reports for a reset, and it must classify as one"
        );

        let inner = GpuWaitError::TimedOut {
            waited: TEST_LIMIT,
            limit: GPU_WAIT,
        };
        let message = format!(
            "render_segment 0 failed: {:?}",
            RenderError::GpuTimeout(inner.to_string())
        );
        assert!(
            !is_device_lost_text(&message),
            "{message:?} is a wait that ran out; blaming the driver would send the user \
             to the wrong fix"
        );
    }

    /// `MapFailed` has to survive the same route, and it is the one case where the
    /// export must not claim a driver reset: `wgpu` 0.19's map error is opaque
    /// (`BufferAsyncError` carries no reason), so the honest report is "the map
    /// failed".
    #[test]
    fn a_failed_map_is_not_invented_as_a_device_loss() {
        use crate::render::device::is_device_lost_text;

        let text = GpuWaitError::MapFailed("wgpu says no".to_string()).to_string();
        assert!(
            !is_device_lost_text(&text),
            "{text:?} says nothing about the driver and must not be read as if it did"
        );
    }
}
