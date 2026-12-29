//! Leases for encoder workers that a cancelled export had to detach.
//!
//! A detached worker is still running: it was not killed, it was only stopped being waited
//! for. Until its closure returns it may still hold the encoder session, the muxer, and the
//! queue it was parked in. Starting another export while that is true is not safe:
//!
//! * the detached video worker still owns its `AVCodecContext` and hardware encoder session
//!   (NVENC/AMF/QSV), and a second session opened while the first is wedged in a driver call
//!   can fail against vendor session limits or a held driver lock;
//! * it shares the `Arc<Muxer>` of the abandoned export, so the abandoned
//!   `<stem>.incomplete<ext>` file is still open - a second export to the same output stages
//!   to the same name, which either fails with a sharing violation (Windows) or lets two
//!   writers interleave into one container.
//!
//! The liveness signal is the worker's own stack frame: the lease is an `Arc` clone moved into
//! the worker closure, so its strong count reaches zero only when that closure returns (by
//! return, `?`, or panic). Nothing polls, signals or kills the worker from outside.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// A worker thread's claim that it is still alive.
///
/// Created by [`crate::export::engine`] for each worker closure, which owns one strong clone
/// for exactly as long as it runs. The dispatch thread keeps its own clone until it stops the
/// worker; when it has to detach the worker instead, it registers a `Weak` of the lease in
/// [`DetachedRegistry`] and drops its own, which is what leaves the worker's clone as the only
/// thing keeping the entry alive.
pub struct WorkerLease {
    label: &'static str,
    staging: PathBuf,
}

impl WorkerLease {
    pub fn new(label: &'static str, staging: &Path) -> Arc<Self> {
        Arc::new(Self {
            label,
            staging: staging.to_path_buf(),
        })
    }

    /// What to call this worker in a sentence a user reads.
    pub fn label(&self) -> &'static str {
        self.label
    }
}

/// The workers that were detached and have not returned yet.
///
/// The production registry is process-wide ([`DetachedRegistry::global`]) because that is the
/// scope of the constraint it guards: a wedged encoder session and an open container belong to
/// the process, not to the export that created them. A test builds its own with
/// [`DetachedRegistry::new`] so that detaching a fake worker cannot refuse an unrelated
/// export running in another test thread.
#[derive(Default)]
pub struct DetachedRegistry {
    entries: Mutex<Vec<Weak<WorkerLease>>>,
}

static GLOBAL: OnceLock<DetachedRegistry> = OnceLock::new();

impl DetachedRegistry {
    /// An empty registry. Only a test wants one of these; see the type's docs.
    pub fn new() -> Self {
        Self::default()
    }

    /// The registry the engine refuses new exports from.
    pub fn global() -> &'static Self {
        GLOBAL.get_or_init(Self::new)
    }

    /// Remember that the worker behind `lease` was detached and is still running.
    ///
    /// Only a `Weak` is stored, so the registry can never keep a detached worker - or anything
    /// it owns - alive.
    pub fn register(&self, lease: &Arc<WorkerLease>) {
        let mut entries = self.lock();
        reap(&mut entries);
        entries.push(Arc::downgrade(lease));
    }

    /// Why a new export has to be refused right now, or `None` when every detached worker has
    /// exited and a new export is safe.
    pub fn reason(&self) -> Option<String> {
        let mut entries = self.lock();
        reap(&mut entries);
        let stuck: Vec<String> = entries
            .iter()
            .filter_map(Weak::upgrade)
            .map(|lease| {
                format!(
                    "{} (unfinished file at {})",
                    lease.label,
                    lease.staging.display()
                )
            })
            .collect();
        if stuck.is_empty() {
            return None;
        }
        Some(format!(
            "A previous export was cancelled, but its {} never stopped and is still running. \
             Nexir cannot start another export while it is alive, because it may still be using \
             the hardware encoder and the unfinished file. Wait for it to exit; if it does not, \
             restart Nexir (close the app and open it again).",
            stuck.join(", ")
        ))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Weak<WorkerLease>>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Forget the workers that have returned. Their closures dropped the last strong clone, which
/// is the only event that means a worker is gone.
fn reap(entries: &mut Vec<Weak<WorkerLease>>) {
    entries.retain(|weak| weak.strong_count() > 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_detached_worker_blocks_new_exports_until_its_thread_returns() {
        let registry = DetachedRegistry::new();
        let lease = WorkerLease::new("video encoder", Path::new("C:/out/movie.incomplete.mp4"));

        assert!(
            registry.reason().is_none(),
            "nothing detached yet, so a new export is safe"
        );

        registry.register(&lease);
        let reason = registry
            .reason()
            .expect("a live detached worker must block a new export");
        assert!(
            reason.contains("video encoder"),
            "the refusal must name the stuck worker: {reason}"
        );
        assert!(
            reason.contains("movie.incomplete.mp4"),
            "and the file it may still hold: {reason}"
        );
        assert!(
            reason.to_lowercase().contains("restart nexir"),
            "and the one thing the user can still do about it: {reason}"
        );

        // Dropping the last strong clone is exactly what the worker closure's return (or panic)
        // does. The registry only holds a `Weak`, so it cannot keep it alive on its own.
        drop(lease);
        assert!(
            registry.reason().is_none(),
            "once the worker thread has returned, a new export must be allowed"
        );
    }

    #[test]
    fn the_block_ends_when_the_detached_thread_returns() {
        use std::sync::mpsc;
        use std::time::Duration;

        let registry = DetachedRegistry::new();
        let lease = WorkerLease::new("audio encoder", Path::new("C:/out/movie.incomplete.mp4"));
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (finished_tx, finished_rx) = mpsc::channel::<()>();

        // The worker closure owns one strong clone for as long as it runs.
        let held = Arc::clone(&lease);
        std::thread::Builder::new()
            .name("detached-lease-test".into())
            .spawn(move || {
                let lease = held;
                let _ = release_rx.recv();
                // Dropped before the exit signal: the production worker likewise only stops
                // blocking the registry when its closure unwinds, and a signal sent while the
                // clone is still alive would make the assertion below race that unwinding.
                drop(lease);
                let _ = finished_tx.send(());
            })
            .expect("spawn the fake worker");

        // Dispatch registers the worker and drops its own clone, as it does on detach.
        registry.register(&lease);
        drop(lease);
        assert!(
            registry.reason().is_some(),
            "the worker thread is still parked, so it still blocks"
        );

        release_tx.send(()).expect("release the fake worker");
        // The exit signal is waited for with a timeout rather than by joining, so a lease that
        // somehow outlived its worker fails this test instead of parking the suite.
        finished_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the fake worker must exit once it is released");
        assert!(
            registry.reason().is_none(),
            "a returning worker closure has dropped its clone, so the block is over"
        );
    }

    /// The refusal has to name every worker still held by the registry, because the two
    /// workers of one export are detached independently of each other.
    #[test]
    fn every_still_running_worker_is_named_in_the_refusal() {
        let registry = DetachedRegistry::new();
        let video = WorkerLease::new("video encoder", Path::new("C:/out/a.incomplete.mp4"));
        let audio = WorkerLease::new("audio encoder", Path::new("C:/out/a.incomplete.mp4"));
        registry.register(&video);
        registry.register(&audio);

        drop(video);
        let reason = registry
            .reason()
            .expect("the audio worker is still running");
        assert!(
            reason.contains("audio encoder") && !reason.contains("video encoder"),
            "the returned worker must drop out of the message: {reason}"
        );
    }
}
