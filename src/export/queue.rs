use crate::export::progress::ExportControl;
use crate::export::renderer::RawFrame;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

/// How many items the queue holds before a producer has to wait for a slot.
///
/// `pub(crate)` so the export teardown tests can fill it without hardcoding the depth.
pub(crate) const QUEUE_DEPTH: usize = 8;

/// How long [`EncoderQueue::push`] waits between attempts on a full queue.
///
/// The wait keeps the retry loop from spinning a core while the encoder is keeping
/// up, and bounds how long a cancelled export can stay parked: one poll interval.
/// Five milliseconds is short enough that Cancel feels immediate.
const PUSH_RETRY_WAIT: Duration = Duration::from_millis(5);

/// The frame queue between the render thread and the CPU encoder worker.
///
/// Both ends reach it through one `Arc<EncoderQueue>`, which is why the `Receiver` lives
/// here instead of being moved into the worker. The cost of that shape is the reason
/// `close_on_exit` exists and is not a courtesy: while a `Receiver` is alive, a `push` on
/// a full queue blocks waiting for a slot, and a worker that has already died will never
/// free one.
pub struct EncoderQueue {
    tx: mpsc::SyncSender<QueueItem>,
    /// `None` once the encoder worker has finished. See `close`.
    rx: Mutex<Option<mpsc::Receiver<QueueItem>>>,
    /// The same fact as `rx` having been taken, in a form another thread can ask about.
    ///
    /// `rx`'s mutex is held across a blocking `recv` by [`EncoderQueue::pop`], so reading
    /// `rx` from the teardown would queue behind the very worker the teardown is waiting
    /// for - which is also why [`EncoderQueue::close`] is private. The teardown needs to
    /// know whether a stop signal could still be read at all, and that is a one-bit
    /// question. Set by `close` before the receiver is dropped, so it is true no later than
    /// the disconnection it stands for.
    closed: AtomicBool,
}

pub enum QueueItem {
    Frame(RawFrame),
    /// Ask the NVENC worker to hand `slot` back, i.e. to drain the in-flight picture that
    /// still owns its NV12 buffer and say so on the [`slot_gate`] channel.
    ///
    /// The render thread sends this before it waits, because the answer can only come from
    /// the worker and a worker with an empty queue is parked in `pop` — see
    /// `ExportRenderer::acquire_nvenc_slot`, which is the only sender. It is the queue-side
    /// half of the backpressure that the render thread used to apply itself, by blocking in
    /// `EncodeInterop::reclaim_slot`.
    NeedSlot {
        slot: usize,
    },
    /// One frame the render thread has already written into the NVENC encoder's own
    /// NV12 `slot`, in encoder timebase.
    ///
    /// There is no pixel payload, which is the entire point of the zero-copy path: the
    /// bytes never leave the GPU, and the buffer they sit in belongs to the encoder
    /// worker rather than to this thread. The worker's caller therefore has to be told
    /// when the encoder has finished *reading* a slot, which is what
    /// [`slot_gate`] is for.
    GpuFrame {
        pts: i64,
        slot: usize,
    },
    SegmentDone {
        segment_index: usize,
    },
    AllDone,
}

/// Why [`EncoderQueue::push`] could not hand an item over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushFailed {
    /// The export was cancelled while this push was waiting for a queue slot.
    ///
    /// Kept distinct from [`PushFailed::WorkerFinished`]: a cancel is the user's
    /// request and has to end as a normal cancelled export, while a disconnected
    /// queue is a dead worker whose own error the dispatcher reports instead.
    Cancelled,
    /// The encoder worker has finished, so nothing queued from here on would be encoded.
    ///
    /// This is `mpsc`'s disconnection, which is only reachable through `close`: the
    /// `Receiver` is owned by the queue, so it outlives the worker unless the worker
    /// drops it on its way out.
    WorkerFinished,
}

/// Closes an [`EncoderQueue`] when it goes out of scope.
///
/// Returned by [`EncoderQueue::close_on_exit`]. A `Drop` guard rather than a trailing
/// `close()` call because the worker this guards leaves by `?`, by `return` and by panic,
/// and all three have to disconnect the queue. A receiver left alive behind a dead worker
/// is a render thread parked inside `send` forever: the export reports progress until it
/// stops reporting anything, Cancel does not reach a thread blocked in `send`, and the
/// encoder's real error is never reported because the dispatch thread never gets as far
/// as joining the worker.
pub struct QueueCloseOnExit<'a> {
    queue: &'a EncoderQueue,
}

impl Drop for QueueCloseOnExit<'_> {
    fn drop(&mut self) {
        self.queue.close();
    }
}

impl EncoderQueue {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::sync_channel(QUEUE_DEPTH);
        Self {
            tx,
            rx: Mutex::new(Some(rx)),
            closed: AtomicBool::new(false),
        }
    }

    /// Hand one item to the encoder worker, waiting for a slot if the queue is full.
    ///
    /// Retries with the same item via `try_send` rather than parking in a blocking
    /// `send`, so a render thread waiting on a full queue still notices cancellation:
    /// a blocking `send` never returned when the user hit Cancel, leaving the export
    /// stuck in "Cancelling..." with the render thread unreachable. On `Full` the same
    /// item is retried after [`PUSH_RETRY_WAIT`]; nothing is dropped or reordered.
    ///
    /// Fails once the worker has closed the queue (`WorkerFinished`). `mpsc` disconnects
    /// a channel when its `Receiver` drops, and the worker closes it via `close_on_exit`
    /// on every exit path. Before this returned `()` and logged at `debug`, a dead
    /// worker left the render thread rendering the rest of the timeline into a queue
    /// nobody read.
    pub fn push(&self, mut item: QueueItem, control: &ExportControl) -> Result<(), PushFailed> {
        loop {
            if control.is_cancelled() {
                return Err(PushFailed::Cancelled);
            }
            match self.tx.try_send(item) {
                Ok(()) => return Ok(()),
                // `try_send` hands the item back when the queue is full, which is what
                // lets the retry keep the exact same frame in the exact same order.
                Err(mpsc::TrySendError::Full(returned)) => {
                    item = returned;
                    std::thread::sleep(PUSH_RETRY_WAIT);
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err(PushFailed::WorkerFinished);
                }
            }
        }
    }

    /// Tell the encoder worker to flush and stop, giving up at `deadline`.
    ///
    /// This is the only way to stop the queue, and it is bounded on purpose. The call it
    /// replaces was a blocking `send`, which is correct for an export that ran to the end -
    /// the worker is reading, and it has to be told to flush - and fatal for a cancelled
    /// one, where the thread being waited for may be the one that will never read again:
    /// that is what left the Export window saying "Cancelling..." with no ending. A caller
    /// that has not been cancelled yet passes a short deadline and asks again, which is what
    /// `stop_workers` does; see [`crate::export::engine`] and [`Self::is_closed`].
    ///
    /// Returns `false` when `AllDone` was not handed over - either the worker had already
    /// gone, or the queue was still full when the deadline passed. Either way the caller has
    /// a worker that is not going to come back on the strength of this call alone, which is
    /// what the deadline was for. [`Self::is_closed`] tells the two apart.
    pub fn finish_by(&self, deadline: Instant) -> bool {
        let mut item = QueueItem::AllDone;
        loop {
            match self.tx.try_send(item) {
                Ok(()) => return true,
                Err(mpsc::TrySendError::Disconnected(_)) => return false,
                Err(mpsc::TrySendError::Full(returned)) => {
                    item = returned;
                    let now = Instant::now();
                    if now >= deadline {
                        return false;
                    }
                    // Never sleep past the deadline: a caller that allowed 10 ms must not
                    // wait `PUSH_RETRY_WAIT` for it.
                    std::thread::sleep(PUSH_RETRY_WAIT.min(deadline - now));
                }
            }
        }
    }

    /// Drop the `Receiver`, which is what disconnects every parked and future `push`.
    ///
    /// Private on purpose: only the worker may close the queue, because `pop` holds this
    /// mutex across a blocking `recv` and a `close` from another thread would wait behind
    /// it. The worker closes the queue from its own thread, after `pop` has returned, via
    /// `close_on_exit`. The one other caller is the export teardown test helper, which uses it
    /// to release a queue whose worker is gone - the same situation a real worker's
    /// `close_on_exit` produces.
    ///
    /// Idempotent, and it does not send `AllDone`: it says "no worker is coming back", not
    /// "the render is over". Poison is recovered with `into_inner` because the guarded
    /// value is a plain `Option` around an `mpsc` type with no Rust-side invariant to
    /// break, and this must not be the thing that panics on the way out of a dying worker.
    pub(crate) fn close(&self) {
        let mut guard = self
            .rx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let receiver = guard.take();
        drop(guard);
        self.closed.store(true, Ordering::Release);
        drop(receiver);
    }

    /// Whether the worker has closed the queue, i.e. whether anything sent from here could
    /// still be read.
    ///
    /// Deliberately the flag and not `rx`: see the field. The alternative callers have is
    /// [`EncoderQueue::finish_by`] returning `false`, which cannot be acted on by itself -
    /// it means either "the worker is gone" or "the deadline passed", and says no more.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Close the queue when the returned guard drops. See [`QueueCloseOnExit`].
    pub fn close_on_exit(&self) -> QueueCloseOnExit<'_> {
        QueueCloseOnExit { queue: self }
    }

    /// Next item, or `None` once there will be no more: the worker left, the queue was
    /// closed, or the sender is gone.
    ///
    /// A poisoned mutex is read as `None` rather than made to panic here, because the caller
    /// treats `None` as "drain and exit", which is the safe reading from a thread that is on
    /// its way out anyway. The same goes for `try_pop`.
    pub fn pop(&self) -> Option<QueueItem> {
        let mut guard = self.rx.lock().ok()?;
        guard.as_mut()?.recv().ok()
    }

    pub fn try_pop(&self) -> Option<QueueItem> {
        let mut guard = self.rx.lock().ok()?;
        guard.as_mut()?.try_recv().ok()
    }
}

impl Default for EncoderQueue {
    fn default() -> Self {
        Self::new()
    }
}

// ── The NVENC slot hand-off ──────────────────────────────────────────────────
//
// The CPU path hands the encoder worker *bytes*, so the worker can fall behind and nothing is
// corrupted: the render thread owns its readback buffers and reuses them on its own schedule.
// The zero-copy path cannot do that. Its NV12 input buffers belong to the encoder session, and
// the encoder reads one of them asynchronously — so the render thread must not write slot
// `N % S` again until the picture it last queued from that slot has come back out of NVENC.
// That constraint used to be enforced by calling `EncodeInterop::reclaim_slot` inline, on the
// render thread, which is precisely the driver call a hung encoder never returns from.
//
// With the encoder on its own thread, the constraint is enforced by one token per picture:
//
//   * the render thread calls [`SlotGate::mark_written`] when it queues a frame for `slot`;
//   * the worker calls [`SlotReleaser::mark_busy`] when NVENC accepts that picture and
//     [`SlotReleaser::release_freed`] when NVENC has finished reading it, which sends `slot`;
//   * before writing `slot` again the render thread asks [`SlotGate::needs_release`] and, if
//     the answer is yes, requests the release through the queue and waits on
//     [`SlotGate::wait_until_free`].
//
// The two counters are the load-bearing part, and each exists to stop one specific failure:
//
//   * A slot is released at most once per picture ([`SlotReleaser::in_use`]). Releasing purely
//     from "the encoder says it is idle" sends a second token for the same encode as soon as
//     anything drains eagerly, and the next request then consumes a stale token and writes a
//     buffer the driver is still mapping. Corrupted frames, no error.
//   * A request is only made when something is actually outstanding
//     ([`SlotGate::needs_release`]). A slot no frame has been queued into can never produce a
//     token, so a render thread that waited for one on frame 0 would sit there forever — the
//     pipeline deadlocks on the first frame, before NVENC has been given anything. This is not
//     hypothetical: it is the first version of this hand-off, and it hung every NVENC export.
//
// So the token is a fact about a picture, never a permission slip handed out in advance, and an
// idle pipeline costs one flag read instead of a round trip through the worker.

/// Why [`SlotGate::wait_until_free`] could not hand the slot over.
///
/// The two cases have to stay distinct for the same reason
/// [`EncoderQueue::push`] keeps them distinct: one is the user's request and ends as a
/// cancelled export, the other is a dead worker whose own error the coordinator reads by
/// joining it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotWaitFailed {
    /// The export was cancelled while this wait was parked.
    Cancelled,
    /// The encoder worker has finished, so no slot will ever be released again.
    WorkerFinished,
}

/// Build the two halves of the NVENC slot hand-off for a session with `slot_count`
/// pipeline slots.
///
/// Nothing is outstanding on either side at first, which is true: a session's buffers have been
/// registered with NVENC, but no picture has been queued into any of them.
pub fn slot_gate(slot_count: usize) -> (SlotReleaser, SlotGate) {
    let (tx, rx) = mpsc::channel();
    (
        SlotReleaser {
            tx,
            in_use: vec![false; slot_count],
        },
        SlotGate {
            rx,
            outstanding: vec![false; slot_count],
        },
    )
}

/// The encoder worker's half of [`slot_gate`]: it says which slots NVENC has let go of.
///
/// It tracks the slots it has taken on, because the render thread's view of that is
/// necessarily behind: the worker is the only one who knows when a picture actually
/// reached NVENC.
pub struct SlotReleaser {
    tx: mpsc::Sender<usize>,
    in_use: Vec<bool>,
}

impl SlotReleaser {
    pub fn slot_count(&self) -> usize {
        self.in_use.len()
    }

    /// Record that the picture just submitted into `slot` is now NVENC's problem, and so will
    /// owe exactly one release.
    ///
    /// Called after `EncodeInterop::encode_frame` returned, so a picture the driver
    /// rejected is never marked, and a slot nobody handed over can never produce a
    /// token that frees it twice. This is the other half of the pairing with
    /// [`SlotGate::mark_written`]: the gate counts a picture as outstanding from the moment it
    /// is queued and stops when this call's token arrives, which is why releasing is driven by
    /// this list rather than by the encoder being idle.
    pub fn mark_busy(&mut self, slot: usize) {
        let len = self.in_use.len();
        self.in_use[slot % len] = true;
    }

    /// Release every slot `is_busy` says NVENC has finished with, and only those.
    ///
    /// `is_busy` is `EncodeInterop::slot_is_busy`. Releasing is driven by the encoder's
    /// own state rather than by a count of packets, so a drain that produced nothing —
    /// a picture still buffered for reordering, a poisoned session — releases nothing,
    /// which is the honest answer and the one that keeps the render thread from
    /// overwriting a buffer the driver may still be reading.
    ///
    /// A closed channel is not an error: it means the render thread has stopped
    /// listening, and the export is already ending.
    pub fn release_freed(&mut self, is_busy: impl Fn(usize) -> bool) {
        let len = self.in_use.len();
        for slot in 0..len {
            if self.in_use[slot] && !is_busy(slot) {
                self.in_use[slot] = false;
                let _ = self.tx.send(slot % len);
            }
        }
    }
}

/// The render thread's half of [`slot_gate`]: it will not write a slot whose last queued
/// picture NVENC has not given back.
pub struct SlotGate {
    rx: mpsc::Receiver<usize>,
    /// One queued picture per slot that has not been released yet. Paired one-to-one with
    /// [`SlotReleaser::mark_busy`], which is what makes a token mean exactly one picture.
    outstanding: Vec<bool>,
}

impl SlotGate {
    pub fn slot_count(&self) -> usize {
        self.outstanding.len()
    }

    /// Record that a picture was queued for `slot`, so writing `slot` now needs a release.
    ///
    /// Call it when the frame is queued, not when it is rendered: the encoder may finish the
    /// picture and release the slot before this thread looks again, and a flag raised after that
    /// would leave a slot held by a token already spent.
    pub fn mark_written(&mut self, slot: usize) {
        let len = self.outstanding.len();
        self.outstanding[slot % len] = true;
    }

    /// Whether `slot` still holds a picture NVENC has not finished reading.
    ///
    /// `false` means the render thread may write the slot immediately, with no request and no
    /// wait — the fast path that keeps an idle pipeline from paying a queue round trip per
    /// frame, and the only correct answer for a slot nothing has been queued into yet.
    pub fn needs_release(&mut self, slot: usize) -> bool {
        // Best effort and non-blocking on purpose. Whatever has already arrived is folded into
        // the answer; a release still in flight is picked up by `wait_until_free`.
        let _ = self.collect_releases();
        let len = self.outstanding.len();
        self.outstanding[slot % len]
    }

    /// Wait until NVENC has finished reading `slot`, so its NV12 buffer may be written.
    ///
    /// Only call this after the release has been requested through the queue: the worker sends
    /// the token in answer to that request, and a wait for a slot nothing was ever queued into
    /// has no answer. [`Self::needs_release`] is the question that decides it.
    ///
    /// Sleeps no more than it must: the wait is a timed receive on the release channel, not a
    /// poll loop that sleeps and then looks. Both bound Cancel at one [`PUSH_RETRY_WAIT`]
    /// interval, which is what a thread parked here needs — a hung encoder is exactly the case
    /// where no token ever arrives, so only the timeout ends the wait — but only the receive wakes
    /// the moment a token lands. The difference is the entire cost of the hand-off: measured on a
    /// 300-frame 1920x1080p export (RTX 3050), the same pipeline with a `sleep` here ran at 178 fps
    /// against 443 fps on the inline-encode build it replaced; with this receive it runs at 441.
    ///
    /// Tokens for slots other than `slot` are consumed and remembered, so waiting for one slot
    /// never loses the news that another came free.
    pub fn wait_until_free(
        &mut self,
        slot: usize,
        control: &ExportControl,
    ) -> Result<(), SlotWaitFailed> {
        let len = self.outstanding.len();
        let slot = slot % len;
        loop {
            match self.collect_releases() {
                Ok(()) => {}
                // A dead worker means no more tokens, but a cancel still outranks it: the user
                // asked for this export to stop, and that is the ending they get.
                Err(SlotWaitFailed::WorkerFinished) if control.is_cancelled() => {
                    return Err(SlotWaitFailed::Cancelled)
                }
                Err(failed) => return Err(failed),
            }
            if !self.outstanding[slot] {
                return Ok(());
            }
            if control.is_cancelled() {
                return Err(SlotWaitFailed::Cancelled);
            }
            match self.rx.recv_timeout(PUSH_RETRY_WAIT) {
                Ok(freed) => self.outstanding[freed % len] = false,
                // Nothing yet. The loop re-reads the cancel flag, which is the only way a
                // cancelled export leaves a wait no encoder will ever answer.
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if control.is_cancelled() {
                        return Err(SlotWaitFailed::Cancelled);
                    }
                    return Err(SlotWaitFailed::WorkerFinished);
                }
            }
        }
    }

    /// Take every release already in flight and clear the slots they stand for.
    ///
    /// A token for a slot whose flag is already clear cannot happen while both halves keep their
    /// own rules — one token per queued picture, one flag per queued picture — and is ignored if
    /// it does, because the honest reading of it is "nothing is outstanding".
    fn collect_releases(&mut self) -> Result<(), SlotWaitFailed> {
        let len = self.outstanding.len();
        loop {
            match self.rx.try_recv() {
                Ok(freed) => self.outstanding[freed % len] = false,
                Err(mpsc::TryRecvError::Empty) => return Ok(()),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(SlotWaitFailed::WorkerFinished)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn frame(index: usize) -> QueueItem {
        QueueItem::Frame(RawFrame {
            frame_index: index,
            pts: 0,
            data: vec![0u8; 8],
        })
    }

    #[test]
    fn a_queued_frame_is_popped_once_and_nothing_comes_after_the_queue_is_closed() {
        let queue = EncoderQueue::new();
        let control = ExportControl::new();
        assert!(queue.push(frame(0), &control).is_ok());
        assert!(matches!(queue.pop(), Some(QueueItem::Frame(_))));
        assert!(queue.try_pop().is_none(), "one item in, one item out");

        // Called directly because a test in this module may: production code only reaches
        // `close` through the guard, so that the worker's own thread is the one closing.
        queue.close();

        assert!(queue.pop().is_none(), "a closed queue has no receiver");
        assert_eq!(
            queue.push(frame(1), &control),
            Err(PushFailed::WorkerFinished),
            "a push after the worker finished must say so, not be logged and dropped"
        );
    }

    /// The reason `push` returns a `Result` at all.
    ///
    /// `QUEUE_DEPTH` pushes fill the channel with nobody consuming, so the ninth parks.
    /// Then the worker finishes - here that is this thread dropping its guard, which drops
    /// the `Receiver` - and the parked `send` has to come back as an error. If `mpsc` left
    /// that thread parked, the export would hang with the progress bar stuck where the
    /// encoder died, and Cancel could not reach a thread blocked inside `send`.
    #[test]
    fn a_push_parked_on_a_full_queue_fails_when_the_worker_finishes() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let queue = std::sync::Arc::new(EncoderQueue::new());
        let control = ExportControl::new();
        for i in 0..QUEUE_DEPTH {
            queue
                .push(frame(i), &control)
                .expect("the queue has room before anything is drained");
        }

        // This thread stands in for the encoder worker: holding the guard is the whole
        // difference between a queue with a living worker and a finished one.
        let _closed_on_exit = queue.close_on_exit();

        // Stands in for the render thread, which is the caller that blocks.
        let returned = std::sync::Arc::new(AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&returned);
        let rendering = std::sync::Arc::clone(&queue);
        let render_control = control.clone();
        let render = std::thread::Builder::new()
            .name("queue-push-test-render".into())
            .spawn(move || {
                let outcome = rendering.push(frame(QUEUE_DEPTH), &render_control);
                flag.store(true, Ordering::SeqCst);
                outcome
            })
            .expect("spawn the pushing render thread");

        std::thread::sleep(std::time::Duration::from_millis(250));
        assert!(
            !returned.load(Ordering::SeqCst),
            "the ninth push came back while the worker was alive and the queue was still \
             full, so it never parked and this test would prove nothing"
        );

        drop(_closed_on_exit);
        let outcome = render
            .join()
            .expect("the render thread must not panic on the way out");
        assert_eq!(
            outcome,
            Err(PushFailed::WorkerFinished),
            "a push that was parked when the worker finished has to report the worker, not \
             wait for a slot that no frame will ever free"
        );
    }

    /// Same mechanism, driven the way the engine drives it: the guard is created inside
    /// the worker and the queue is never closed by hand.
    #[test]
    fn the_guard_closes_the_queue_when_the_worker_panics() {
        let queue = std::sync::Arc::new(EncoderQueue::new());
        let control = ExportControl::new();
        let panicking = std::sync::Arc::clone(&queue);
        let handle = std::thread::spawn(move || {
            let _closed_on_exit = panicking.close_on_exit();
            panic!("the encoder worker died at frame 3");
        });
        let panicked = handle.join().is_err();

        assert!(panicked, "the test thread must actually panic");
        assert_eq!(
            queue.push(frame(0), &control),
            Err(PushFailed::WorkerFinished),
            "a panic has to disconnect the queue as reliably as a return does, or the \
             render thread waits for a worker that is gone"
        );
    }

    /// Cancel has to reach a render thread that is already parked on a full queue.
    ///
    /// Nothing reads from this queue, so the ninth push cannot complete on its own.
    /// The bounded wait below is the point: if `push` went back to a blocking `send`,
    /// this test fails after the deadline instead of hanging the whole test suite.
    #[test]
    fn cancel_releases_a_push_parked_on_a_full_queue() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        let queue = std::sync::Arc::new(EncoderQueue::new());
        let control = ExportControl::new();
        for i in 0..QUEUE_DEPTH {
            queue
                .push(frame(i), &control)
                .expect("the queue has room before anything is drained");
        }

        let returned = std::sync::Arc::new(AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&returned);
        let rendering = std::sync::Arc::clone(&queue);
        let render_control = control.clone();
        let render = std::thread::Builder::new()
            .name("queue-cancel-test-render".into())
            .spawn(move || {
                let outcome = rendering.push(frame(QUEUE_DEPTH), &render_control);
                flag.store(true, Ordering::SeqCst);
                outcome
            })
            .expect("spawn the pushing render thread");

        std::thread::sleep(Duration::from_millis(250));
        assert!(
            !returned.load(Ordering::SeqCst),
            "the ninth push came back before cancel while the queue was still full, so \
             it never parked and this test would prove nothing"
        );

        let cancel_at = Instant::now();
        control.cancel();

        let deadline = Duration::from_secs(2);
        while !returned.load(Ordering::SeqCst) && cancel_at.elapsed() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        if !returned.load(Ordering::SeqCst) {
            // Free one slot so the (broken) blocking push can return before we panic;
            // otherwise the failure would leave a thread parked for the whole process.
            let _ = queue.pop();
            let _ = render.join();
            panic!("cancel did not release a push parked on a full queue within {deadline:?}");
        }

        let outcome = render
            .join()
            .expect("the render thread must not panic on the way out");
        assert_eq!(
            outcome,
            Err(PushFailed::Cancelled),
            "cancel is its own outcome, not a dead-worker error"
        );
        assert!(
            cancel_at.elapsed() < deadline,
            "cancel took {:?}, longer than the bounded wait",
            cancel_at.elapsed()
        );
    }

    /// A push that waited on a full queue still delivers its frame exactly once, and the
    /// queue stays in order once a consumer starts draining it.
    #[test]
    fn a_push_waiting_on_a_full_queue_lands_once_and_in_order_when_it_drains() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        let queue = std::sync::Arc::new(EncoderQueue::new());
        let control = ExportControl::new();
        for i in 0..QUEUE_DEPTH {
            queue
                .push(frame(i), &control)
                .expect("the queue has room before anything is drained");
        }

        let returned = std::sync::Arc::new(AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&returned);
        let rendering = std::sync::Arc::clone(&queue);
        let render_control = control.clone();
        let render = std::thread::Builder::new()
            .name("queue-drain-test-render".into())
            .spawn(move || {
                let outcome = rendering.push(frame(QUEUE_DEPTH), &render_control);
                flag.store(true, Ordering::SeqCst);
                outcome
            })
            .expect("spawn the pushing render thread");

        std::thread::sleep(Duration::from_millis(250));
        assert!(
            !returned.load(Ordering::SeqCst),
            "the ninth push must wait for a slot while the queue is full"
        );

        let mut received = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while received.len() < QUEUE_DEPTH + 1 {
            if let Some(QueueItem::Frame(f)) = queue.try_pop() {
                received.push(f.frame_index);
            } else if Instant::now() >= deadline {
                panic!(
                    "expected {} frames in order, got {:?} within {deadline:?}",
                    QUEUE_DEPTH + 1,
                    received
                );
            } else {
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        let outcome = render
            .join()
            .expect("the render thread must not panic on the way out");
        assert!(outcome.is_ok());
        assert_eq!(
            received,
            (0..=QUEUE_DEPTH).collect::<Vec<_>>(),
            "every frame must arrive exactly once, in order, with the parked frame at the end"
        );
    }

    /// `finish` is a blocking `send`, so a full queue with a worker that never reads keeps the
    /// dispatch thread parked forever. `finish_by` is the cancelled path's way out: it has to
    /// give up at the deadline rather than wait for a slot.
    ///
    /// The call is made on a helper thread and bounded from the test thread, so even a
    /// regression to the blocking `finish` fails this test after `BOUND` instead of hanging
    /// the suite. If it does fail that way, the test closes the queue to release the stuck
    /// helper before panicking.
    #[test]
    fn finish_by_gives_up_at_the_deadline_when_the_worker_stops_reading() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        const BOUND: Duration = Duration::from_secs(2);

        let queue = Arc::new(EncoderQueue::new());
        let control = ExportControl::new();
        for i in 0..QUEUE_DEPTH {
            queue
                .push(frame(i), &control)
                .expect("the queue has room before anything is drained");
        }

        let returned = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&returned);
        let finishing = Arc::clone(&queue);
        let start = Instant::now();
        let helper = std::thread::Builder::new()
            .name("queue-finish-by-test".into())
            .spawn(move || {
                let outcome = finishing.finish_by(Instant::now() + Duration::from_millis(80));
                flag.store(true, Ordering::SeqCst);
                outcome
            })
            .expect("spawn the finish_by helper");

        while !returned.load(Ordering::SeqCst) && start.elapsed() < BOUND {
            std::thread::sleep(Duration::from_millis(5));
        }
        if !returned.load(Ordering::SeqCst) {
            // Release the (regressed) blocking send so the helper can be joined before the
            // panic: closing drops the Receiver and wakes it with Disconnected.
            queue.close();
            let _ = helper.join();
            panic!(
                "finish_by did not return within {BOUND:?} on a full queue with a worker that \
                 never reads; it is blocking past its deadline"
            );
        }

        let delivered = helper.join().expect("the finish_by helper must not panic");
        assert!(
            !delivered,
            "finish_by must report that AllDone was not delivered when it gave up"
        );
        assert!(
            start.elapsed() < BOUND,
            "finish_by took {:?}, past the {BOUND:?} bound",
            start.elapsed()
        );
    }

    /// The other half: a worker that keeps reading still gets `AllDone`, so a cancelled
    /// export whose worker is merely busy ends normally instead of being reported hung.
    ///
    /// The worker's verdict arrives over a channel with a timeout rather than through `join`, so
    /// a `finish_by` that stopped delivering `AllDone` fails this test instead of leaving the
    /// worker parked in `pop` forever.
    #[test]
    fn finish_by_delivers_all_done_to_a_worker_that_keeps_reading() {
        use std::sync::mpsc;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        const BOUND: Duration = Duration::from_secs(2);

        let queue = Arc::new(EncoderQueue::new());
        let control = ExportControl::new();
        for i in 0..QUEUE_DEPTH {
            queue
                .push(frame(i), &control)
                .expect("the queue has room before anything is drained");
        }

        let draining = Arc::clone(&queue);
        let (verdict_tx, verdict_rx) = mpsc::channel::<bool>();
        let worker = std::thread::Builder::new()
            .name("queue-reads-test".into())
            .spawn(move || {
                // Slow enough that the queue stays full long enough for finish_by to retry at
                // least once, fast enough to be well inside the deadline.
                std::thread::sleep(Duration::from_millis(120));
                let mut saw_all_done = false;
                while let Some(item) = draining.pop() {
                    if matches!(item, QueueItem::AllDone) {
                        saw_all_done = true;
                        break;
                    }
                }
                let _ = verdict_tx.send(saw_all_done);
            })
            .expect("spawn the fake worker");

        let delivered = queue.finish_by(Instant::now() + Duration::from_secs(5));
        let saw_all_done = match verdict_rx.recv_timeout(BOUND) {
            Ok(saw) => {
                worker.join().expect("the fake worker must not panic");
                saw
            }
            Err(error) => {
                // Release the worker before failing, so a regression fails the suite forward
                // rather than leaving this thread parked in `pop`.
                queue.close();
                let _ = worker.join();
                panic!(
                    "the draining worker never reported back within {BOUND:?} ({error}), so \
                     finish_by did not hand it AllDone"
                );
            }
        };
        assert!(
            delivered,
            "AllDone should be delivered while the worker drains"
        );
        assert!(saw_all_done, "the worker must observe AllDone");
    }

    /// A queue the worker has already closed says so immediately rather than sleeping out
    /// the deadline.
    #[test]
    fn finish_by_returns_immediately_on_a_closed_queue() {
        use std::time::Instant;

        let queue = EncoderQueue::new();
        queue.close();
        let started = Instant::now();
        let delivered = queue.finish_by(started + Duration::from_secs(10));
        assert!(!delivered, "a closed queue cannot take AllDone");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "finish_by must not wait on a closed queue: took {:?}",
            started.elapsed()
        );
    }

    // ── The NVENC slot hand-off ──────────────────────────────────────────────
    //
    // These stand in for the encoder with a [`SlotReleaser`] this thread drives, and for
    // the render thread with a helper thread. The hung encoder is simulated, not
    // injected: a real `EncodeInterop` is simply absent, and the two failure modes it
    // would produce - never releasing a slot, and going away - are the two things the
    // render thread has to survive. Production code has no hook for either.

    /// The parking that issue #25 describes for the zero-copy path: an encoder that
    /// never returns a slot, and a render thread waiting on that slot. The wait is now
    /// this code's own, so Cancel has to reach it.
    ///
    /// The wait runs on a helper thread and is bounded from here, so a `wait_until_free`
    /// that went back to a blocking `recv` fails after `BOUND` instead of hanging the
    /// suite. The failure path drops the releaser first: closing the channel is what
    /// wakes a parked blocking `recv`, and a failed test must not leave a thread behind.
    #[test]
    fn a_slot_wait_parked_by_an_encoder_that_never_releases_ends_as_a_cancel() {
        use std::time::Instant;

        const BOUND: Duration = Duration::from_secs(2);
        const PARKED: Duration = Duration::from_millis(250);

        let (releaser, gate) = slot_gate(4);
        let control = ExportControl::new();
        let render_control = control.clone();
        let (outcome_tx, outcome_rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("slot-gate-cancel-test".into())
            .spawn(move || {
                let mut gate = gate;
                gate.mark_written(0);
                let outcome = gate.wait_until_free(0, &render_control);
                let _ = outcome_tx.send(outcome);
            })
            .expect("spawn the waiting render thread");

        std::thread::sleep(PARKED);
        match outcome_rx.recv_timeout(Duration::ZERO) {
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            other => panic!(
                "the slot wait came back ({other:?}) while the encoder held it and nothing \
                 was cancelled, so it never parked and this test would prove nothing"
            ),
        }

        let cancelled_at = Instant::now();
        control.cancel();
        let outcome = match outcome_rx.recv_timeout(BOUND) {
            Ok(outcome) => outcome,
            Err(error) => {
                drop(releaser);
                let _ = outcome_rx.recv_timeout(BOUND);
                panic!(
                    "cancel did not release a slot wait parked by a hung encoder within \
                     {BOUND:?} ({error})"
                );
            }
        };
        assert_eq!(
            outcome,
            Err(SlotWaitFailed::Cancelled),
            "cancel is its own outcome, not a dead-worker error"
        );
        assert!(
            cancelled_at.elapsed() < BOUND,
            "cancel took {:?} to reach the slot wait",
            cancelled_at.elapsed()
        );
    }

    /// The negative control for the test above: an encoder that gives the slot back ends
    /// the same wait normally, with nothing cancelled. Without this the cancel test would
    /// pass on a `wait_until_free` that simply always reported cancellation.
    #[test]
    fn an_encoder_that_returns_a_slot_ends_the_wait_normally() {
        let (mut releaser, mut gate) = slot_gate(4);
        let control = ExportControl::new();
        gate.mark_written(0);
        releaser.mark_busy(0);

        // The encoder has read the picture: `slot_is_busy` says no, which is the whole
        // input `release_freed` gets from the real worker.
        releaser.release_freed(|_| false);
        assert_eq!(
            gate.wait_until_free(0, &control),
            Ok(()),
            "a released slot must come back without a cancel"
        );
    }

    /// The encoder worker has finished - returned, panicked, been dropped - while the
    /// render thread was parked. It has to hear that rather than wait for a release that
    /// can no longer come, because the coordinator reads the worker's real error by
    /// joining it and can only do that if the render loop stops.
    ///
    /// Same bounded-helper shape as the cancel test, for the same reason.
    #[test]
    fn a_slot_wait_reports_the_encoder_worker_that_went_away() {
        const BOUND: Duration = Duration::from_secs(2);
        const PARKED: Duration = Duration::from_millis(250);

        let (releaser, gate) = slot_gate(4);
        let control = ExportControl::new();
        let render_control = control.clone();
        let (outcome_tx, outcome_rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("slot-gate-gone-test".into())
            .spawn(move || {
                let mut gate = gate;
                gate.mark_written(1);
                let outcome = gate.wait_until_free(1, &render_control);
                let _ = outcome_tx.send(outcome);
            })
            .expect("spawn the waiting render thread");

        std::thread::sleep(PARKED);
        assert!(
            outcome_rx.recv_timeout(Duration::ZERO).is_err(),
            "the wait came back \
             while the worker was alive and the slot still held, so it never parked"
        );

        // Dropping the last `Sender` is what a returning or panicking worker's closure
        // does to its own local clone.
        drop(releaser);
        let outcome = match outcome_rx.recv_timeout(BOUND) {
            Ok(outcome) => outcome,
            Err(error) => panic!("the wait outlived the encoder worker ({error})"),
        };
        assert_eq!(
            outcome,
            Err(SlotWaitFailed::WorkerFinished),
            "a worker that is gone is not a cancel"
        );
    }

    /// A slot is only freed by its own release.
    ///
    /// The naive implementation - "any token means the wait is over" - passes every
    /// end-to-end export test whenever the encoder happens to stay one slot ahead, and
    /// corrupts frames when it does not: the render thread writes slot 3's NV12 buffer
    /// while NVENC is still reading slot 3, because a token for slot 0 was read as
    /// permission. This test pins the keying, and pins the other half: a release that
    /// arrives while a different slot is being waited for is remembered, not dropped.
    #[test]
    fn a_slot_is_only_ever_freed_by_its_own_release() {
        let (mut releaser, mut gate) = slot_gate(4);
        let control = ExportControl::new();

        // Slot 1: written, encoded, released while nobody is waiting for it.
        gate.mark_written(1);
        releaser.mark_busy(1);
        releaser.release_freed(|_| false);

        // Slot 0: written and taken by the encoder, which has not finished with it.
        gate.mark_written(0);
        releaser.mark_busy(0);

        assert_eq!(
            gate.wait_until_free(1, &control),
            Ok(()),
            "slot 1's release had already arrived and must not have been lost"
        );
        assert!(
            matches!(gate.rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
            "slot 1's token must be consumed by slot 1's wait, not left to free a later one"
        );

        // Cancelling is the only way to leave this wait, and returning Ok would mean the
        // buffered slot-1 token had been read as permission to write slot 0.
        control.cancel();
        assert_eq!(
            gate.wait_until_free(0, &control),
            Err(SlotWaitFailed::Cancelled),
            "slot 0 is still held by the encoder: no other slot's release may free it"
        );
    }

    /// The question that decides whether a frame costs a queue round trip - and the one whose
    /// wrong answer hung every NVENC export the first time this hand-off was written.
    ///
    /// A token is a fact about a picture, so a slot nothing was ever queued into can never
    /// produce one. Asking for its release and waiting was therefore a deadlock on frame 0, before
    /// NVENC had been given anything; the tests that run the real pipeline cannot tell the
    /// difference between "waiting" and "wedged", which is why this one is here.
    #[test]
    fn a_slot_nothing_was_queued_into_needs_no_request_and_no_wait() {
        let (releaser, mut gate) = slot_gate(4);
        for slot in 0..releaser.slot_count() {
            assert!(
                !gate.needs_release(slot),
                "a fresh session has no picture outstanding in slot {slot}, so a render thread \
                 that asked the worker for it would wait for a release that cannot exist"
            );
        }

        // Queueing a picture is what creates the need - not rendering one.
        gate.mark_written(1);
        assert!(
            gate.needs_release(1),
            "a queued picture has to be released before its slot is written again"
        );
        assert!(
            !gate.needs_release(0),
            "one picture in slot 1 says nothing about slot 0"
        );
    }

    /// The other half of the same fast path, and the reason it does not cost throughput: when the
    /// encoder has already given a slot back on its own, `needs_release` sees the token and the
    /// frame skips both the request and the wait.
    ///
    /// Without this the pipeline would pay a queue round trip - and, worse, a `PUSH_RETRY_WAIT`
    /// sleep any time the token had not landed yet - on every frame of every GPU export, to ask
    /// for something the worker had already handed over.
    #[test]
    fn an_early_release_is_seen_without_a_request() {
        let (mut releaser, mut gate) = slot_gate(4);
        let control = ExportControl::new();
        gate.mark_written(2);
        releaser.mark_busy(2);
        assert!(gate.needs_release(2), "NVENC still holds it");

        releaser.release_freed(|_| false);
        assert!(
            !gate.needs_release(2),
            "the release had already arrived, so this frame needs no request"
        );
        assert_eq!(
            gate.wait_until_free(2, &control),
            Ok(()),
            "and a wait that does run still agrees the slot is free"
        );
    }

    /// A slot stays needed until *its own* picture is released.
    ///
    /// The naive reading - "the encoder drained something, so we can write" - passes every
    /// end-to-end export test whenever the encoder happens to stay a slot ahead, and corrupts
    /// frames when it does not.
    #[test]
    fn a_slot_stays_needed_until_its_own_picture_is_released() {
        let (mut releaser, mut gate) = slot_gate(4);
        gate.mark_written(0);
        gate.mark_written(3);
        releaser.mark_busy(0);
        releaser.mark_busy(3);

        // `is_busy` is the encoder's answer: slot 3's picture is still in there, slot 0's is not.
        releaser.release_freed(|slot| slot == 3);
        assert!(
            !gate.needs_release(0),
            "slot 0's picture came back, so slot 0 is writable"
        );
        assert!(
            gate.needs_release(3),
            "slot 3's picture did not come back: another slot's release is not permission to \
             overwrite it while NVENC is still mapping it"
        );
    }

    /// [`SlotReleaser::release_freed`] releases each slot exactly once, and only when the
    /// encoder says it has let go of it.
    ///
    /// `is_busy` is the encoder's own answer in production (`EncodeInterop::slot_is_busy`).
    /// `|_| true` is that answer from an encoder that never finishes a picture - the hung
    /// driver, at the level of one function - and the assertion is that no token is ever
    /// handed out for it. The same call with `|_| false` is the negative control, and the
    /// third call proves a slot cannot be released twice: a second token for one encode
    /// would let the render thread overwrite a buffer NVENC is still mapping.
    #[test]
    fn the_releaser_hands_out_each_slot_once_and_only_when_the_encoder_lets_go() {
        let (mut releaser, gate) = slot_gate(4);
        releaser.mark_busy(2);

        releaser.release_freed(|_| true);
        assert!(
            matches!(gate.rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
            "an encoder that is still busy gave a slot back anyway"
        );

        releaser.release_freed(|slot| slot != 2);
        assert_eq!(
            gate.rx.try_recv(),
            Ok(2),
            "the slot the encoder let go of has to come back"
        );

        releaser.release_freed(|_| false);
        assert!(
            matches!(gate.rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
            "a slot already released must not produce a second token"
        );
    }

    /// The teardown asks whether the worker is gone before it tries the stop signal, and it asks
    /// from a thread whose whole purpose is waiting for that worker. `rx` cannot answer: `pop`
    /// holds its mutex across a blocking `recv`, so the question would queue behind the very
    /// thread that has to answer it - which is the same reason `close` is private.
    #[test]
    fn a_closed_queue_says_so_without_waiting_behind_the_worker() {
        let queue = Arc::new(EncoderQueue::new());
        let (holding_tx, holding_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let parked = {
            let queue = Arc::clone(&queue);
            std::thread::Builder::new()
                .name("queue-pop-under-test".into())
                .spawn(move || {
                    // Exactly the lock `pop` takes, held across a wait: a worker that is parked
                    // on an empty queue is inside `recv` with this mutex in hand.
                    let guard = queue.rx.lock().unwrap();
                    let _ = holding_tx.send(());
                    let _ = release_rx.recv_timeout(Duration::from_secs(2));
                    drop(guard);
                })
                .expect("spawn the parked worker")
        };
        holding_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the worker should be inside the queue's mutex");

        let started = Instant::now();
        assert!(
            !queue.is_closed(),
            "the worker is parked, not gone, and that is the difference the teardown acts on"
        );
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "the answer must not come from the mutex the worker is holding: {:?}",
            started.elapsed()
        );

        release_tx.send(()).expect("release the parked worker");
        parked
            .join()
            .expect("the parked worker should come back when released");

        // And the same question now reads the other way, which is what stops the teardown
        // offering a stop signal to a worker that will never read it.
        queue.close();
        assert!(
            queue.is_closed(),
            "closing must be visible to other threads"
        );
        assert!(
            !queue.finish_by(Instant::now()),
            "a closed queue does not take the stop signal, which is why the two are read together"
        );
    }
}
