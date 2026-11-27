//! Opening the meter's log file without ever clobbering one.
//!
//! The log path is persisted plugin state, so it can arrive from a project or
//! a shared preset, and the automatable `Log` parameter is what opens it.  Two
//! rules keep that harmless:
//!
//! - **Never overwrite.** The file is opened with `create_new`.  If the name
//!   is taken, a numbered sibling (`session-1.csv`, `session-2.csv`, …) is
//!   used instead, so every logging run gets its own file and nothing that
//!   already exists is truncated.
//! - **Absolute log paths only.** The path must be absolute and end in
//!   `.csv`, `.json` or `.jsonl` (which also selects the [`LogFormat`]), so a
//!   preset cannot aim the logger at a shell profile, an autostart entry, or
//!   wherever the host's working directory happens to be.
//!
//! This is the plugin crate's file I/O — the [`MeterLogger`] only ever sees a
//! sink — kept outside the `nih`-gated `plugin` module so it is unit-tested.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rt_loudness_core::MeterBroadcast;

use crate::engine::{LogFormat, MeterLogger};

/// Highest numbered suffix tried before giving up on a taken name.
const MAX_SUFFIX: u32 = 999;

/// The log format implied by `path`'s extension (case-insensitive): `.csv` →
/// CSV, `.json` / `.jsonl` → JSON Lines; anything else → `None`.
pub fn log_format_for(path: &Path) -> Option<LogFormat> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "csv" => Some(LogFormat::Csv),
        "json" | "jsonl" => Some(LogFormat::Json),
        _ => None,
    }
}

/// Check that `path` is acceptable as a log file and return its format.
///
/// # Errors
///
/// [`ErrorKind::InvalidInput`] if `path` is relative or has no log extension.
pub fn validate_log_path(path: &Path) -> io::Result<LogFormat> {
    if !path.is_absolute() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "log file path must be absolute",
        ));
    }
    log_format_for(path).ok_or_else(|| {
        io::Error::new(
            ErrorKind::InvalidInput,
            "log file must end in .csv, .json or .jsonl",
        )
    })
}

/// A freshly created, empty log file.
#[derive(Debug)]
pub struct LogFile {
    /// The open file, write-only.
    pub file: File,
    /// Where it was actually created (may carry a numbered suffix).
    pub path: PathBuf,
    /// Format selected by the extension.
    pub format: LogFormat,
}

/// Create a new log file at `path`, or at the first free numbered sibling if
/// `path` is taken.  An existing file is never opened, let alone truncated.
///
/// **File I/O** — off the audio thread only.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if [`validate_log_path`] rejects `path`.
/// - [`ErrorKind::AlreadyExists`] if `path` and all its numbered siblings
///   exist.
/// - Any other I/O error from creating the file (missing directory,
///   permissions, …).
pub fn create_log_file(path: &Path) -> io::Result<LogFile> {
    let format = validate_log_path(path)?;
    let candidates = std::iter::once(path.to_path_buf())
        .chain((1..=MAX_SUFFIX).map(|index| numbered_sibling(path, index)));
    for candidate in candidates {
        // `create_new` is atomic (O_EXCL): no check-then-create race, and a
        // symlink at the name counts as taken rather than being followed.
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                return Ok(LogFile {
                    file,
                    path: candidate,
                    format,
                });
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        ErrorKind::AlreadyExists,
        format!("{} and its numbered siblings already exist", path.display()),
    ))
}

/// `dir/stem.ext` → `dir/stem-<index>.ext`.
fn numbered_sibling(path: &Path, index: u32) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let extension = path.extension().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!("{stem}-{index}.{extension}"))
}

/// Open a new log file for the persisted `path` and start a [`MeterLogger`]
/// on it.  Returns the worker and the file it actually writes to.
///
/// **File I/O, spawns a thread** — off the audio thread only.
///
/// # Errors
///
/// [`ErrorKind::NotFound`] when no path is set, otherwise whatever
/// [`create_log_file`] or [`MeterLogger::start`] reports.  If the logger
/// cannot start, the file just created is removed again.
pub fn start_log(
    path: Option<&str>,
    broadcast: Arc<MeterBroadcast>,
    period: Duration,
) -> io::Result<(MeterLogger, PathBuf)> {
    let path = path
        .filter(|value| !value.is_empty())
        .ok_or_else(|| io::Error::new(ErrorKind::NotFound, "no log file set"))?;
    let log = create_log_file(Path::new(path))?;
    match MeterLogger::start(log.file, log.format, broadcast, period) {
        Ok(logger) => Ok((logger, log.path)),
        Err(error) => {
            let _ = fs::remove_file(&log.path);
            Err(error)
        }
    }
}

/// What the logger is doing, for the editor's status line.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum LogStatus {
    /// `Log` is off.
    #[default]
    Off,
    /// Writing to this file.
    Logging(PathBuf),
    /// The last start attempt (or the running worker) failed.
    Failed(String),
}

impl LogStatus {
    /// The status after accounting for a worker that hit a write error
    /// mid-run (`writer_failed`): a `Logging` status becomes `Failed`.
    pub fn with_writer_failed(self, writer_failed: bool) -> Self {
        match self {
            LogStatus::Logging(_) if writer_failed => {
                LogStatus::Failed("write failed, logging stopped".to_string())
            }
            other => other,
        }
    }

    /// One-line status text.
    pub fn label(&self) -> String {
        match self {
            LogStatus::Off => "Log off".to_string(),
            LogStatus::Logging(path) => format!("Logging to {}", path.display()),
            LogStatus::Failed(reason) => format!("Log error: {reason}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh, empty scratch directory unique to `name` and this process.
    fn scratch_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rt-loudness-log-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn format_follows_extension() {
        assert_eq!(log_format_for(Path::new("/a/b.csv")), Some(LogFormat::Csv));
        assert_eq!(log_format_for(Path::new("/a/b.CSV")), Some(LogFormat::Csv));
        assert_eq!(
            log_format_for(Path::new("/a/b.json")),
            Some(LogFormat::Json)
        );
        assert_eq!(
            log_format_for(Path::new("/a/b.jsonl")),
            Some(LogFormat::Json)
        );
        assert_eq!(log_format_for(Path::new("/a/.bashrc")), None);
        assert_eq!(log_format_for(Path::new("/a/b.desktop")), None);
        assert_eq!(log_format_for(Path::new("/a/b")), None);
    }

    #[test]
    fn relative_and_non_log_paths_are_rejected() {
        let relative = validate_log_path(Path::new("session.csv")).unwrap_err();
        assert_eq!(relative.kind(), ErrorKind::InvalidInput);

        let absolute = std::env::temp_dir().join("profile.sh");
        let wrong_extension = validate_log_path(&absolute).unwrap_err();
        assert_eq!(wrong_extension.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn creates_the_requested_file_when_free() {
        let dir = scratch_dir("free");
        let path = dir.join("session.json");
        let log = create_log_file(&path).unwrap();
        assert_eq!(log.path, path);
        assert_eq!(log.format, LogFormat::Json);
        assert!(path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// An existing file keeps its contents; the new run gets the next
    /// numbered name.
    #[test]
    fn existing_file_is_never_truncated() {
        let dir = scratch_dir("taken");
        let path = dir.join("session.csv");
        fs::write(&path, "precious").unwrap();
        fs::write(dir.join("session-1.csv"), "also precious").unwrap();

        let log = create_log_file(&path).unwrap();
        assert_eq!(log.path, dir.join("session-2.csv"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "precious");
        assert_eq!(
            fs::read_to_string(dir.join("session-1.csv")).unwrap(),
            "also precious"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A symlink at the requested name is skipped, not followed.
    #[cfg(unix)]
    #[test]
    fn symlink_at_name_is_not_followed() {
        let dir = scratch_dir("symlink");
        let target = dir.join("target.txt");
        fs::write(&target, "keep me").unwrap();
        let path = dir.join("session.csv");
        std::os::unix::fs::symlink(&target, &path).unwrap();

        let log = create_log_file(&path).unwrap();
        assert_eq!(log.path, dir.join("session-1.csv"));
        assert_eq!(fs::read_to_string(&target).unwrap(), "keep me");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_directory_is_reported() {
        let dir = scratch_dir("missing");
        let path = dir.join("no-such-dir").join("session.csv");
        let error = create_log_file(&path).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn start_log_without_path_is_an_error() {
        let broadcast = Arc::new(MeterBroadcast::new());
        for path in [None, Some("")] {
            let error = start_log(path, broadcast.clone(), Duration::from_millis(5))
                .err()
                .expect("no path must fail");
            assert_eq!(error.kind(), ErrorKind::NotFound);
        }
    }

    #[test]
    fn start_log_writes_to_a_new_file() {
        let dir = scratch_dir("start");
        let path = dir.join("session.csv");
        fs::write(&path, "precious").unwrap();

        let broadcast = Arc::new(MeterBroadcast::new());
        let requested = path.to_str().unwrap();
        let (logger, written) =
            start_log(Some(requested), broadcast, Duration::from_millis(5)).unwrap();
        logger.stop();

        assert_eq!(written, dir.join("session-1.csv"));
        assert!(
            fs::read_to_string(&written)
                .unwrap()
                .starts_with("elapsed_s,")
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "precious");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn status_labels() {
        assert_eq!(LogStatus::default(), LogStatus::Off);
        assert_eq!(LogStatus::Off.label(), "Log off");
        let logging = LogStatus::Logging(PathBuf::from("/tmp/a.csv"));
        assert_eq!(logging.label(), "Logging to /tmp/a.csv");
        assert_eq!(
            LogStatus::Failed("no log file set".to_string()).label(),
            "Log error: no log file set"
        );
    }

    #[test]
    fn writer_failure_turns_logging_into_failed() {
        let logging = LogStatus::Logging(PathBuf::from("/tmp/a.csv"));
        assert_eq!(logging.clone().with_writer_failed(false), logging);
        assert!(matches!(
            logging.with_writer_failed(true),
            LogStatus::Failed(_)
        ));
        // Only a running log can fail mid-run.
        assert_eq!(LogStatus::Off.with_writer_failed(true), LogStatus::Off);
    }
}
