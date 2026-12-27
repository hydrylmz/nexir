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

#[derive(Debug, Clone)]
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
    Cancelled,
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
