//! A persistent log for the failures a guest's own output does not show.
//!
//! A game that stops with a nil resource, or a fault inside translated code,
//! usually leaves nothing a person can read: a launcher owns the terminal, or
//! the window simply vanishes. Every line the Metal runtime reports is
//! appended here as well as printed, and the fault handler writes to the same
//! pre-opened descriptor with `write(2)` - the one write which is safe in a
//! signal handler.
//!
//! `ROSEMARY_LOG` names the file, `0` turns the log off, and an unset value
//! uses the platform's state directory.

use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

/// The descriptor the fault handler writes to, or -1. A raw descriptor rather
/// than a `File` because only `write(2)` is async-signal-safe.
static FAULT_FD: AtomicI32 = AtomicI32::new(-1);

/// The open log, held for the life of the process.
static LOG: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// How large the log may grow before the previous one is rotated aside.
const MAX_LOG_BYTES: u64 = 8 << 20;

/// Open the log, install the Metal sink, and note the run.
///
/// Idempotent and best-effort: a path which cannot be opened leaves logging
/// off rather than failing the run.
pub fn install(program: &str) {
    let Some(path) = log_path() else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_some() {
        return;
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    rotate(&path);
    let Ok(file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    else {
        return;
    };
    // The descriptor stays valid because the file moves into `LOG`, which lives
    // for the process. Stored before the file is published so the handler can
    // never see a descriptor it does not own.
    FAULT_FD.store(file.as_raw_fd(), Ordering::Release);
    *log = Some(file);
    drop(log);
    metal::set_log_sink(metal_sink);
    note(&format!(
        "rosemary {} starting: {program}",
        env!("CARGO_PKG_VERSION")
    ));
}

/// Append one timestamped line, if the log is open.
pub fn note(message: &str) {
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let Some(file) = log.as_mut() else {
        return;
    };
    let _ = writeln!(file, "{} {message}", timestamp());
    let _ = file.flush();
}

/// The descriptor [`install`] opened, or -1. Called from the fault handler, so
/// it only loads an atomic.
pub(crate) fn fault_fd() -> i32 {
    FAULT_FD.load(Ordering::Acquire)
}

/// The Metal runtime reports through here; it must not call back into Metal.
fn metal_sink(line: &str) {
    note(line);
}

/// The log path, or `None` where logging is off.
fn log_path() -> Option<PathBuf> {
    match std::env::var_os("ROSEMARY_LOG") {
        None => default_path(),
        Some(value) => {
            let text = value.to_string_lossy();
            match text.trim().to_ascii_lowercase().as_str() {
                "" | "1" | "on" | "true" | "yes" => default_path(),
                "0" | "off" | "false" | "no" => None,
                _ => Some(PathBuf::from(value)),
            }
        }
    }
}

fn default_path() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME")?;
        return Some(
            PathBuf::from(home)
                .join("Library/Logs/rosemary")
                .join("rosemary.log"),
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        let base = std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/state"))
            })?;
        Some(base.join("rosemary").join("rosemary.log"))
    }
}

/// Move an oversized log aside once, so a run after a crash still starts with
/// the crash visible rather than appended to an unbounded file.
fn rotate(path: &Path) {
    let Ok(metadata) = std::fs::metadata(path) else {
        return;
    };
    if metadata.len() <= MAX_LOG_BYTES {
        return;
    }
    let mut previous = path.as_os_str().to_owned();
    previous.push(".1");
    let _ = std::fs::rename(path, PathBuf::from(previous));
}

/// UTC, because a log is read on whatever machine the user has.
fn timestamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = now.as_secs();
    let (year, month, day) = civil_from_days((seconds / 86_400) as i64);
    let rest = seconds % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}Z",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// Days since 1970-01-01 to a Gregorian date, after Howard Hinnant's
/// `civil_from_days`.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = match mp < 10 {
        true => mp + 3,
        false => mp - 9,
    };
    let year = match month <= 2 {
        true => year + 1,
        false => year,
    };
    (year, month as u32, day as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_epoch_is_a_known_date() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
    }

    #[test]
    fn a_leap_day_is_a_known_date() {
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
    }

    #[test]
    fn a_note_reaches_the_open_file() {
        let path =
            std::env::temp_dir().join(format!("rosemary-log-test-{}.log", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .expect("a temporary log");
        *LOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
        note("a note");
        let text = std::fs::read_to_string(&path).expect("the log just written");
        assert!(text.contains("a note"), "log held {text:?}");
        *LOG.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let _ = std::fs::remove_file(path);
    }
}
