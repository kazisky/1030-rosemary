use super::*;

/// The process's Vulkan tracing switch, shared with `vulkan.rs`.
#[inline(always)]
fn tracing() -> bool {
    #[dynamic]
    static ENABLED: bool = std::env::var_os("ROSEMARY_TRACE_METAL").is_some();

    *ENABLED
}

/// Write one module to `ROSEMARY_SPIRV_OUT`, so that a driver which rejects or
/// crashes on a shader can be met with the exact bytes it was given.
///
/// A driver's SPIR-V front end is not a validator, and a module `spirv-val`
/// accepts can still take one down; the file is the only way to tell which of
/// the thousands a game compiles was the one.
pub(super) fn dump_spirv(entry: &str, words: &[u32]) {
    let Some(directory) = std::env::var_os("ROSEMARY_SPIRV_OUT") else {
        return;
    };
    let directory = std::path::PathBuf::from(directory);
    if std::fs::create_dir_all(&directory).is_err() {
        return;
    }
    // An entry point name is a Metal identifier, but nothing guarantees that of
    // a name a translated library carries, and this becomes a path.
    let safe: String = entry
        .chars()
        .map(|c| match c.is_ascii_alphanumeric() || c == '_' {
            true => c,
            false => '_',
        })
        .collect();
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let mut path = directory.join(&safe);
    // Two libraries may carry the same entry point name with different bodies.
    let mut ordinal = 0;
    while path.exists() {
        ordinal += 1;
        path = directory.join(format!("{safe}.{ordinal}"));
    }
    path.set_extension("spv");
    let _ = std::fs::write(path, bytes);
}

/// A host sink for every line this module reports, installed by the driver so
/// that a failure reaches a file even when the terminal is owned by a launcher
/// or the window simply vanishes.
static LOG_SINK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Install `sink` for every reported line. Called once, before guest code. The
/// sink must not call back into Metal: it runs while the caller may hold a
/// reporting lock.
pub fn set_log_sink(sink: fn(&str)) {
    LOG_SINK.store(sink as *mut (), std::sync::atomic::Ordering::Release);
}

/// Print one line and give it to the sink, if any.
pub(crate) fn emit_line(line: &str) {
    eprintln!("{line}");
    let raw = LOG_SINK.load(std::sync::atomic::Ordering::Acquire);
    if !raw.is_null() {
        // SAFETY: `set_log_sink` stores nothing but a `fn(&str)`, and the
        // pointer is read only after that release store.
        let sink: fn(&str) = unsafe { std::mem::transmute(raw) };
        sink(line);
    }
}

pub fn trace(message: impl std::fmt::Display) {
    if tracing() {
        emit_line(&format!("rosemary: Metal: {message}"));
    }
}

/// Report a message once however often the runtime reaches it, so that a gap a
/// frame runs into does not fill the log.
pub fn trace_once(message: impl std::fmt::Display) {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    if !tracing() {
        return;
    }
    let message = message.to_string();
    {
        let mut seen = SEEN.lock().expect("trace list");
        if seen.contains(&message) {
            return;
        }
        seen.push(message.clone());
    }
    emit_line(&format!("rosemary: Metal: {message}"));
}

/// Report a failure the guest will see, once per distinct message, even
/// without `ROSEMARY_TRACE_METAL`. A guest handed a nil resource usually stops
/// with no reason of its own, so this is the only place the Vulkan failure is
/// written down.
pub fn report_once(message: impl std::fmt::Display) {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let message = message.to_string();
    {
        let mut seen = SEEN.lock().expect("reported failures");
        if seen.contains(&message) {
            return;
        }
        seen.push(message.clone());
    }
    emit_line(&format!("rosemary: Metal: {message}"));
}

/// Report one milestone the first time the runtime reaches it.
///
/// A runtime which never draws and a runtime which draws nothing visible look
/// the same in a game's own log, so each first dispatch, draw and present says
/// so once.
pub fn milestone(what: &'static str) {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    if !tracing() {
        return;
    }
    {
        let mut seen = SEEN.lock().expect("milestone list");
        if seen.contains(&what) {
            return;
        }
        seen.push(what);
    }
    emit_line(&format!("rosemary: Metal: first {what}"));
}
