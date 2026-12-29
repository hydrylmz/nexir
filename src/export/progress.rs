use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How often [`ExportDispatch::wait`] re-checks the dispatch thread.
///
/// Ten milliseconds is far below anything a human notices on exit and far above
/// the cost of a poll, and the wait is only ever entered when an export is
/// actually running.
const DISPATCH_POLL: Duration = Duration::from_millis(10);

/// The export's dispatch thread, kept as a handle instead of discarded.
///
/// [`crate::export::engine::ExportEngine::start`] used to drop this handle, so
/// nothing in the process could tell whether the thread had reached the muxer
/// trailer and the file rename yet. That mattered once a device loss could end
/// the app: the UI thread reaches `elwt::Exit` within one frame, while the export
/// thread still has to drain two workers, close the container and move the file
/// into place, and the process simply ended wherever it happened to be.
///
/// [`ExportEngine::start`]: crate::export::engine::ExportEngine::start
pub struct ExportDispatch {
    handle: Option<JoinHandle<()>>,
}

impl ExportDispatch {
    pub(crate) fn new(handle: JoinHandle<()>) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    /// Has the dispatch thread finished, by any route including a panic?
    pub fn is_finished(&self) -> bool {
        self.handle.as_ref().map_or(true, JoinHandle::is_finished)
    }

    /// Wait up to `limit` for the dispatch thread to finish.
    ///
    /// `false` means the wait ran out, not that the export failed. It is
    /// deliberately bounded: a driver wedged mid-submission must not be able to
    /// turn closing the window into a hang, so the caller logs and exits anyway.
    /// Dropping the handle detaches the thread, exactly as before this existed.
    pub fn wait(&mut self, limit: Duration) -> bool {
        let started = Instant::now();
        while !self.is_finished() {
            if started.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(DISPATCH_POLL);
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProgressUpdate {
    pub frames_done: usize,
    pub total_frames: usize,
    pub elapsed: Duration,
    pub eta: Option<Duration>,
    pub fps: f64,
    pub phase: ExportPhase,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExportPhase {
    Rendering,
    Encoding,
    Muxing,
    Paused,
    /// Stopped by the user, carrying the path the unfinished file is staged at.
    ///
    /// The phase has to carry it because the phase is all that crosses this channel: the
    /// staging name is derived inside the engine, and without it a caller can say only
    /// that the export was cancelled, not where its partial is. It is also the difference
    /// between "nothing was written" and "nothing was written *at the name you asked
    /// for*" - the staged file is real, and the user is the one who has to delete it.
    Cancelled(String),
    Done,
    Failed(String),
}

impl ProgressUpdate {
    pub fn compute_eta(
        frames_done: usize,
        total_frames: usize,
        elapsed: Duration,
    ) -> Option<Duration> {
        if frames_done < 5 || frames_done >= total_frames {
            return None;
        }
        let fps = frames_done as f64 / elapsed.as_secs_f64();
        if fps < 0.001 {
            return None;
        }
        let remaining_frames = total_frames - frames_done;
        let remaining_secs = remaining_frames as f64 / fps;
        Some(Duration::from_secs_f64(remaining_secs))
    }
}

/// Thread-safe controller for pausing, resuming, and gracefully cancelling an active export.
#[derive(Debug, Clone, Default)]
pub struct ExportControl {
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
}

impl ExportControl {
    pub fn new() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn pause(&self) {
        self.pause.store(true, Ordering::SeqCst);
    }

    pub fn resume(&self) {
        self.pause.store(false, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn is_paused(&self) -> bool {
        self.pause.load(Ordering::Relaxed)
    }
}

#[derive(Clone)]
pub struct ProgressSender {
    tx: mpsc::Sender<ProgressUpdate>,
    start: Instant,
    total: usize,
    control: ExportControl,
}

impl ProgressSender {
    pub fn report(&self, frames_done: usize, phase: ExportPhase) {
        let elapsed = self.start.elapsed();
        let eta = ProgressUpdate::compute_eta(frames_done, self.total, elapsed);
        let fps = if elapsed.as_secs_f64() > 0.0 {
            frames_done as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };
        let _ = self.tx.send(ProgressUpdate {
            frames_done,
            total_frames: self.total,
            elapsed,
            eta,
            fps,
            phase,
        });
    }

    pub fn control(&self) -> &ExportControl {
        &self.control
    }
}

pub struct ProgressReceiver {
    rx: mpsc::Receiver<ProgressUpdate>,
    control: ExportControl,
    dispatch: Option<ExportDispatch>,
}

impl ProgressReceiver {
    /// Attach the thread that produces these updates. Called by
    /// [`ExportEngine::start`](crate::export::engine::ExportEngine::start) so the
    /// owner of a running export can wait for it before exiting.
    pub(crate) fn attach_dispatch(&mut self, dispatch: ExportDispatch) {
        self.dispatch = Some(dispatch);
    }

    /// Whether there is no export dispatch thread left to wait for. True for a
    /// receiver that never had one.
    pub fn dispatch_finished(&self) -> bool {
        self.dispatch
            .as_ref()
            .map_or(true, ExportDispatch::is_finished)
    }

    /// Ask the export's dispatch thread to finish, up to `limit`. Returns `false`
    /// if the thread was still running when the time ran out.
    pub fn wait_for_dispatch(&mut self, limit: Duration) -> bool {
        self.dispatch.as_mut().map_or(true, |d| d.wait(limit))
    }

    pub fn try_recv(&self) -> Option<ProgressUpdate> {
        self.rx.try_recv().ok()
    }

    /// One non-blocking read, and whether anything can ever arrive on this channel again.
    ///
    /// `try_recv` alone cannot answer the question the app has to ask: it collapses "nothing
    /// yet" and "nothing ever again" into the same `None`, and the only thing that tells
    /// them apart is the `TryRecvError` - which consumes an update when there is one. So
    /// both are read here, in the one call, and cannot disagree.
    ///
    /// The second value turning true means no terminal phase is coming. Every sender lives
    /// in an export thread - the coordinator owns one and clones it for the video and audio
    /// workers - and the dispatch thread reports a terminal phase on every path out of its
    /// body, including a caught panic. A channel that is empty *and* has lost every sender
    /// died on a path it was not prepared for: in `queue.finish()`, in `finalise_sync()`, in
    /// the rename. A UI watching only for a terminal phase would wait for it forever.
    ///
    /// An update sent before the death is delivered first: `mpsc` serves buffered values
    /// before reporting the disconnection, so a completed export is never read as an
    /// abandoned one.
    pub fn poll(&self) -> (Option<ProgressUpdate>, bool) {
        match self.rx.try_recv() {
            Ok(update) => (Some(update), false),
            Err(mpsc::TryRecvError::Empty) => (None, false),
            Err(mpsc::TryRecvError::Disconnected) => (None, true),
        }
    }

    pub fn recv(&self) -> Option<ProgressUpdate> {
        self.rx.recv().ok()
    }

    pub fn control(&self) -> &ExportControl {
        &self.control
    }

    pub fn cancel(&self) {
        self.control.cancel();
    }

    pub fn pause(&self) {
        self.control.pause();
    }

    pub fn resume(&self) {
        self.control.resume();
    }
}

pub fn progress_channel(total_frames: usize) -> (ProgressSender, ProgressReceiver) {
    let (tx, rx) = mpsc::channel();
    let control = ExportControl::new();
    (
        ProgressSender {
            tx,
            start: Instant::now(),
            total: total_frames,
            control: control.clone(),
        },
        ProgressReceiver {
            rx,
            control,
            dispatch: None,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_control_flags() {
        let control = ExportControl::new();
        assert!(!control.is_cancelled());
        assert!(!control.is_paused());

        control.pause();
        assert!(control.is_paused());

        control.resume();
        assert!(!control.is_paused());

        control.cancel();
        assert!(control.is_cancelled());
    }

    /// The app clears a running export when a terminal phase arrives, and since the
    /// one-export rule a leftover flag refuses every later export until Nexir restarts. So
    /// "still running" has to be tellable apart from "no report is ever coming": the
    /// dispatch thread reports a terminal phase on every path it planned for, including a
    /// caught panic, and a channel that is empty *and* has lost every sender died on one it
    /// did not plan for.
    #[test]
    fn a_channel_tells_an_export_in_flight_apart_from_one_that_is_not_coming_back() {
        let (tx, rx) = progress_channel(10);
        let worker = tx.clone();

        let (update, gone) = rx.poll();
        assert!(update.is_none(), "nothing has been reported yet");
        assert!(
            !gone,
            "an export whose producers are alive must not look abandoned"
        );

        tx.report(4, ExportPhase::Encoding);
        let (update, gone) = rx.poll();
        assert_eq!(
            update.map(|update| update.phase),
            Some(ExportPhase::Encoding)
        );
        assert!(
            !gone,
            "a read that returns an update is never an abandonment"
        );

        drop(worker);
        let (update, gone) = rx.poll();
        assert!(
            update.is_none() && !gone,
            "the coordinator still holds a sender, so the export is alive"
        );
        drop(tx);
        let (update, gone) = rx.poll();
        assert!(update.is_none(), "there is nothing left to deliver");
        assert!(
            gone,
            "with every sender gone nothing can ever arrive, and only this says so"
        );
    }

    /// The ordering that keeps the last test honest: an ending sent before the thread went
    /// is served first, so an export that completed is never reported as one that died
    /// quietly. Only once the buffered value is taken does the channel read as abandoned.
    #[test]
    fn an_ending_sent_before_the_thread_went_is_still_delivered() {
        let (tx, rx) = progress_channel(10);
        tx.report(10, ExportPhase::Done);
        drop(tx);

        let (update, gone) = rx.poll();
        assert_eq!(
            update.map(|update| update.phase),
            Some(ExportPhase::Done),
            "the buffered ending must reach the caller"
        );
        assert!(!gone, "and must not be reported as an abandoned export");

        let (update, gone) = rx.poll();
        assert!(update.is_none());
        assert!(gone, "and only now is the channel read as finished with");
    }

    /// Both exit paths in the app now wait for a running export, and they promise
    /// not to wait forever: a driver wedged mid-submission must not be able to
    /// turn closing the window into a hang, and a thread that did finish must not
    /// make the app sit out its budget either.
    #[test]
    fn waiting_for_the_dispatch_thread_times_out_instead_of_blocking_exit() {
        let handle = std::thread::spawn(|| std::thread::sleep(Duration::from_millis(400)));
        let (_tx, mut rx) = progress_channel(1);
        assert!(
            rx.dispatch_finished(),
            "a receiver with no thread attached must not look like work to wait for"
        );

        rx.attach_dispatch(ExportDispatch::new(handle));
        assert!(!rx.dispatch_finished(), "the thread sleeps for 400 ms");
        assert!(
            !rx.wait_for_dispatch(Duration::from_millis(60)),
            "the wait must give up rather than block the exit"
        );
        assert!(
            rx.wait_for_dispatch(Duration::from_secs(5)),
            "the same wait must report success once the thread ends"
        );
        assert!(rx.dispatch_finished());

        // The case a detached worker produces: a thread that is not coming back at all. The
        // app's exit path calls this same bounded wait, so closing the window must still be
        // possible; the thread is released before the test ends so nothing outlives it.
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let wedged = std::thread::Builder::new()
            .name("wedged-dispatch-test".into())
            .spawn(move || {
                let _ = release_rx.recv();
            })
            .expect("spawn the wedged dispatch stand-in");
        rx.attach_dispatch(ExportDispatch::new(wedged));
        assert!(
            !rx.wait_for_dispatch(Duration::from_millis(60)),
            "a dispatch thread that never returns must not block the exit"
        );
        drop(release_tx);
    }

    #[test]
    fn test_eta_computation() {
        let elapsed = Duration::from_secs(10);
        let eta = ProgressUpdate::compute_eta(100, 200, elapsed);
        assert!(eta.is_some());
        let eta_dur = eta.unwrap();
        assert_eq!(eta_dur.as_secs(), 10);
    }
}
