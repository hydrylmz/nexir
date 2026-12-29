use crate::export::progress::ExportControl;
use crate::export::renderer::RawFrame;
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
}

pub enum QueueItem {
    Frame(RawFrame),
    SegmentDone { segment_index: usize },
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

    /// Stop the encoder worker without panicking if it has already failed.
    ///
    /// Blocks until a slot frees. That is correct for an export that ran to the end - the
    /// worker is reading, and it has to be told to flush - and wrong for a cancelled one,
    /// where the thread this waits for may be the one that will never read again. A
    /// cancelled export calls [`Self::finish_by`] instead.
    pub fn finish(&self) {
        let _ = self.tx.send(QueueItem::AllDone);
    }

    /// [`Self::finish`], but giving up at `deadline` rather than waiting for a slot forever.
    ///
    /// Returns `false` when `AllDone` was not handed over - either the worker had already
    /// gone, or the queue was still full when the deadline passed. Either way the caller has
    /// a worker that is not going to come back on the strength of this call alone, which is
    /// what the deadline was for.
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
    /// `close_on_exit`.
    ///
    ///
    /// Not public on purpose: only the worker should close the queue, because `pop` holds this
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
        drop(receiver);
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
