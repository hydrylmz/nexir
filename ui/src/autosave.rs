// ui/src/autosave.rs
//
// UI-side autosave coordinator.
//
// `AutosaveState` is stored on `NexirApp` and ticked once per frame from
// `update()`.  It compares the HistoryState change-token against the value
// it last serialized and — if the project has changed AND 30 seconds have
// elapsed since the last write — pushes a new snapshot to the background
// autosave worker.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use nexir::autosave::{AutosaveHandle, spawn_autosave_worker};
use nexir::project::Project;
use nexir::project_file::ProjectFile;

/// How long to wait after the most-recent change before writing the autosave.
const AUTOSAVE_DEBOUNCE: Duration = Duration::from_secs(30);

/// Information about a stale autosave file found at startup (or project open
/// time).  The UI shows a recovery modal until the user dismisses it.
#[derive(Clone, Debug)]
pub struct RecoveryInfo {
    /// Absolute path of the autosave file to restore from.
    pub autosave_path: PathBuf,
    /// Human-readable project name read from inside the autosave file
    /// (used for display in the modal — avoids requiring a full project load).
    pub project_name: String,
    /// Modification time of the autosave file, for display.
    pub modified: Option<std::time::SystemTime>,
}

pub struct AutosaveState {
    handle: AutosaveHandle,
    /// The `change_token` value at the time of the last serialized snapshot.
    last_saved_token: u64,
    /// When the most-recent unsaved change was first detected.
    dirty_since: Option<Instant>,
    /// The last autosave path we wrote to (used for `delete_autosave`).
    pub last_autosave_path: Option<PathBuf>,
}

impl AutosaveState {
    pub fn new() -> Self {
        Self {
            handle: spawn_autosave_worker(),
            last_saved_token: 0,
            dirty_since: None,
            last_autosave_path: None,
        }
    }

    // ─────────────────────────────────────────────
    // Per-frame tick
    // ─────────────────────────────────────────────

    /// Call this once per frame from `NexirApp::update()`.
    ///
    /// `change_token` comes from `HistoryState::change_token()`.
    /// `current_project_path` is `NexirApp::current_project_path`.
    pub fn tick(
        &mut self,
        project: &Project,
        change_token: u64,
        current_project_path: Option<&std::path::Path>,
    ) {
        let now = Instant::now();

        if change_token != self.last_saved_token {
            // Project changed since last autosave.
            if self.dirty_since.is_none() {
                self.dirty_since = Some(now);
            }
        }

        // Fire the autosave if we have been dirty for at least DEBOUNCE seconds.
        let should_save = self
            .dirty_since
            .map(|t| now.duration_since(t) >= AUTOSAVE_DEBOUNCE)
            .unwrap_or(false);

        if should_save {
            self.push_snapshot(project, current_project_path, change_token);
            self.dirty_since = None;
        }
    }

    /// Force an immediate snapshot push without the debounce delay.
    /// Useful on application close / new-project to guarantee the latest
    /// state is saved before we lose it.
    pub fn flush(
        &mut self,
        project: &Project,
        change_token: u64,
        current_project_path: Option<&std::path::Path>,
    ) {
        if change_token != self.last_saved_token {
            self.push_snapshot(project, current_project_path, change_token);
            self.dirty_since = None;
        }
    }

    /// Serialise and write this project NOW, on the calling thread.
    ///
    /// [`flush`](Self::flush) is the normal path: hand the snapshot to the worker
    /// and keep the frame moving. It can only promise the bytes land eventually,
    /// which is worthless in the one situation that needs a promise — the GPU is
    /// gone and the user is about to be told to restart. This writes inline so the
    /// message can honestly say the work was saved.
    ///
    /// Returns the path to resume from, or `None` if the write failed. A caller
    /// that says "saved" without checking has guessed.
    pub fn save_now(
        &mut self,
        project: &Project,
        change_token: u64,
        current_project_path: Option<&std::path::Path>,
    ) -> Option<PathBuf> {
        let path = ProjectFile::autosave_path_for(current_project_path);
        let json = match serde_json::to_string_pretty(&ProjectFile::from(project)) {
            Ok(json) => json,
            Err(e) => {
                log::error!("[autosave] serialisation failed on the fatal path: {}", e);
                return None;
            }
        };

        if !nexir::autosave::write_snapshot_now(&path, &json) {
            return None;
        }

        self.last_saved_token = change_token;
        self.dirty_since = None;
        self.last_autosave_path = Some(path.clone());
        Some(path)
    }

    /// Delete the last-written autosave file (called after an explicit save).
    pub fn delete_last_autosave(&self) {
        if let Some(ref path) = self.last_autosave_path {
            ProjectFile::delete_autosave(path);
        }
    }

    // ─────────────────────────────────────────────
    // Recovery check
    // ─────────────────────────────────────────────

    /// Check whether a stale autosave exists for the given project path.
    ///
    /// - `project_path = None` → check the untitled autosave location.
    /// - `project_path = Some(p)` → check `p.nexp.autosave` and compare
    ///   timestamps with `p`.
    ///
    /// Returns `Some(RecoveryInfo)` if the autosave is newer than the saved
    /// project file (or there is no saved file), `None` otherwise.
    pub fn check_for_recovery(project_path: Option<&std::path::Path>) -> Option<RecoveryInfo> {
        let autosave_path = ProjectFile::autosave_path_for(project_path);

        let reference_mtime = project_path.and_then(|p| std::fs::metadata(p).ok()?.modified().ok());

        let found = ProjectFile::find_autosave_newer_than(&autosave_path, reference_mtime)?;

        // Peek at the project name without a full deserialize (fast path).
        let project_name = peek_project_name_from(&found).unwrap_or_else(|| "Untitled".into());
        let modified = std::fs::metadata(&found)
            .ok()
            .and_then(|m| m.modified().ok());

        Some(RecoveryInfo {
            autosave_path: found,
            project_name,
            modified,
        })
    }

    // ─────────────────────────────────────────────
    // Private helpers
    // ─────────────────────────────────────────────

    fn push_snapshot(
        &mut self,
        project: &Project,
        current_project_path: Option<&std::path::Path>,
        change_token: u64,
    ) {
        let path = ProjectFile::autosave_path_for(current_project_path);
        let pf = ProjectFile::from(project);
        match serde_json::to_string_pretty(&pf) {
            Ok(json) => {
                self.handle.push_snapshot(path.clone(), json);
                self.last_saved_token = change_token;
                self.last_autosave_path = Some(path);
            }
            Err(e) => {
                log::error!("[autosave] serialization failed: {}", e);
            }
        }
    }
}

/// Read just the `name` field from the autosave JSON without fully
/// deserializing the whole project structure.
pub fn peek_project_name_from(path: &std::path::Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    // Simple approach: `serde_json::from_str` into a `serde_json::Value`
    // and extract `name`.
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get("name")?.as_str().map(|s| s.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("nexir_ui_autosave_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The fatal-GPU path is only worth having if what it writes is what the
    /// recovery dialog reads on the next start. Writing a file nothing will offer
    /// is not saving the user's work.
    #[test]
    fn save_now_leaves_a_file_the_recovery_dialog_offers() {
        let dir = scratch_dir("savenow");
        let project_path = dir.join("movie.nexp");
        let mut state = AutosaveState::new();

        let written = state.save_now(&Project::new("Fatal Path"), 3, Some(&project_path));

        let expected = PathBuf::from(format!("{}.autosave", project_path.display()));
        assert_eq!(written.as_deref(), Some(expected.as_path()));
        assert_eq!(
            state.last_autosave_path.as_deref(),
            Some(expected.as_path())
        );

        let recovery = AutosaveState::check_for_recovery(Some(&project_path))
            .expect("what the fatal path wrote should be offered as a recovery");
        assert_eq!(recovery.project_name, "Fatal Path");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The dialog promises the user their work is safe. A failed write has to come
    /// back as a failure so the promise is not made, and the state must not
    /// remember a path that was never written.
    #[test]
    fn a_write_that_cannot_land_is_reported_as_a_failure() {
        let dir = scratch_dir("unwritable");
        let project_path = dir.join("movie.nexp");
        // A directory sitting exactly where the autosave file goes: the atomic
        // rename onto it cannot succeed on any platform.
        std::fs::create_dir_all(dir.join("movie.nexp.autosave")).unwrap();

        let mut state = AutosaveState::new();
        let written = state.save_now(&Project::new("Unsavable"), 1, Some(&project_path));

        assert_eq!(written, None, "a failed write must not look like a save");
        assert_eq!(
            state.last_autosave_path, None,
            "a path that was never written must not be remembered"
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}
