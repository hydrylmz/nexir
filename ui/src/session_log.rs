// ui/src/session_log.rs
//
// Both log files live next to the executable, and until now the next launch
// destroyed them: `nexir_log.txt` was opened with `.truncate(true)` and the panic
// hook wrote `nexir_crash.log` with `fs::write`.
//
// That is what cost the evidence for the 2026-12-26 crash. The session that
// panicked at 23:34:47 wrote the crash report; the relaunch at 23:35 truncated the
// log, so the file that survived described the *second* session — a clean start, a
// playback, a pause — while the panic itself was gone. Relaunching is what people
// do after a crash, so losing the log of the crash is the normal case, not the
// corner case.
//
// So the previous session's files are moved aside before this launch can open
// them. Exactly one previous session is kept: that is the one an investigation
// needs, and it bounds the files at two per log forever.
//
// One caveat worth knowing: two Nexir processes still share one file name. The
// second renames the file out from under the first, whose open handle keeps
// appending to the renamed file. That is strictly less destructive than the
// previous behaviour, where both wrote to the same file at independent offsets.

use std::path::{Path, PathBuf};

/// The running session's log.
pub const LOG_NAME: &str = "nexir_log.txt";
/// The running session's panic report.
pub const CRASH_LOG_NAME: &str = "nexir_crash.log";

/// Where the log files live: next to the executable, never in the working
/// directory, because the app is started from Explorer, a shortcut, or a test
/// script whose current directory is nobody's idea of predictable.
pub fn log_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(|dir| dir.to_path_buf())
}

/// What happened to a log file that was already there.
pub enum Preserved {
    /// No previous session left a file here.
    Nothing,
    /// It was moved to `to` and this launch starts a fresh file.
    Moved { to: PathBuf, bytes: u64 },
    /// It could not be moved, so this launch writes over it.
    Failed { error: String },
}

impl Preserved {
    /// One line for the log, or `None` when there was nothing to say.
    ///
    /// The archive's own modified time is the end-of-session marker; it is not
    /// repeated here because the app has no clock format of its own worth adding
    /// a dependency for.
    pub fn line(&self) -> Option<String> {
        match self {
            Preserved::Nothing => None,
            Preserved::Moved { to, bytes } => Some(format!(
                "[log] kept the previous session's log in {} ({bytes} bytes; its \
                 modified time marks where that session ended)",
                to.display()
            )),
            Preserved::Failed { error } => Some(format!(
                "[log] could not keep the previous log ({error}); this launch overwrites it"
            )),
        }
    }
}

/// `nexir_log.txt` -> `nexir_log.prev.txt`, `nexir_crash.log` -> `nexir_crash.prev.log`.
///
/// The extension stays last so Windows and every editor still treat the archive as
/// the kind of file it is.
fn archive_path(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("nexir_session");
    let name = match path.extension().and_then(|s| s.to_str()) {
        Some(ext) => format!("{stem}.prev.{ext}"),
        None => format!("{stem}.prev"),
    };
    path.with_file_name(name)
}

/// Move `path` aside so this launch cannot overwrite it.
pub fn preserve(path: &Path) -> Preserved {
    if !path.is_file() {
        return Preserved::Nothing;
    }
    let bytes = path.metadata().map(|meta| meta.len()).unwrap_or(0);
    let to = archive_path(path);

    // Only the most recent previous session is kept, so the archive from two
    // sessions ago gives way. Failing to remove it is not worth losing this one
    // over, so `rename` gets to report whatever it reports.
    if to.exists() {
        let _ = std::fs::remove_file(&to);
    }

    match std::fs::rename(path, &to) {
        Ok(()) => Preserved::Moved { to, bytes },
        // Nearly always a reader holding the file open (an editor, a `tail`).
        // Starting the app matters more than keeping the archive, so this is
        // reported through the new log rather than turned into a failed launch.
        Err(error) => Preserved::Failed {
            error: error.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("nexir_ui_session_log_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir for the session log tests");
        dir
    }

    #[test]
    fn the_archive_keeps_the_extension_last() {
        assert_eq!(
            archive_path(Path::new("C:/x/nexir_log.txt")),
            PathBuf::from("C:/x/nexir_log.prev.txt")
        );
        assert_eq!(
            archive_path(Path::new("C:/x/nexir_crash.log")),
            PathBuf::from("C:/x/nexir_crash.prev.log")
        );
        assert_eq!(
            archive_path(Path::new("C:/x/no_extension")),
            PathBuf::from("C:/x/no_extension.prev")
        );
    }

    #[test]
    fn a_first_launch_has_nothing_to_preserve() {
        let dir = scratch("first_launch");
        assert!(matches!(preserve(&dir.join(LOG_NAME)), Preserved::Nothing));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The property the 2026-12-26 investigation was missing: the file the previous
    /// session wrote must still be readable after this launch opens its own.
    #[test]
    fn the_previous_sessions_log_survives_this_launch_opening_its_own() {
        let dir = scratch("survives");
        let log = dir.join(LOG_NAME);
        std::fs::write(&log, "the session that crashed").unwrap();

        assert!(matches!(preserve(&log), Preserved::Moved { .. }));
        assert_eq!(
            std::fs::read_to_string(dir.join("nexir_log.prev.txt")).unwrap(),
            "the session that crashed"
        );

        // What the new session then does: truncate and write. The archive is
        // untouched, which is the entire point.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&log)
            .unwrap();
        drop(file);
        assert_eq!(std::fs::metadata(&log).unwrap().len(), 0);
        assert_eq!(
            std::fs::read_to_string(dir.join("nexir_log.prev.txt")).unwrap(),
            "the session that crashed"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Keeping one previous session, not one per launch: the log directory must not
    /// accumulate a file for every crash a user ever has. Three launches, one
    /// archive, and it always holds the session that ran immediately before this one
    /// — which is the one an investigation reads.
    #[test]
    fn only_the_most_recent_previous_session_is_kept() {
        let dir = scratch("bounded");
        let log = dir.join(LOG_NAME);
        let archive = dir.join("nexir_log.prev.txt");

        for session in ["session one", "session two", "session three"] {
            std::fs::write(&log, session).unwrap();
            assert!(matches!(preserve(&log), Preserved::Moved { .. }));

            let archives: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(|entry| entry.ok())
                .filter(|entry| entry.file_name().to_string_lossy().contains(".prev."))
                .collect();
            assert_eq!(archives.len(), 1, "exactly one archive must survive");
            assert_eq!(
                std::fs::read_to_string(&archive).unwrap(),
                session,
                "the archive must hold the session that ran immediately before this one"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_a_real_previous_session_gets_a_log_line() {
        assert!(Preserved::Nothing.line().is_none());
        let moved = Preserved::Moved {
            to: PathBuf::from("/tmp/nexir_log.prev.txt"),
            bytes: 3077,
        };
        assert!(moved.line().is_some_and(|l| l.contains("3077")));
        let failed = Preserved::Failed {
            error: "Access is denied".into(),
        };
        assert!(failed.line().is_some_and(|l| l.contains("overwrites")));
    }
}
