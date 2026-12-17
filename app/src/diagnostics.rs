//! The log, and crash reports.
//!
//! Leadsheet writes what it does to `logs/leadsheet.log` in its data folder
//! (the previous megabyte is kept as `leadsheet.1.log`). When it crashes, what
//! is known about the crash is saved: a Rust panic with its message, place and
//! backtrace; a fatal signal (Linux and macOS); on macOS also the system's own
//! crash report. At the next launch the app shows it and offers to open it as
//! a GitHub issue, filled in, for the user to read, change and send.

use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const ISSUES: &str = "https://github.com/seba2390/guitar-leadsheet/issues/new";
/// GitHub refuses longer links; the report is shortened to fit.
const MAX_URL: usize = 7500;

static LOG: OnceLock<Mutex<Option<File>>> = OnceLock::new();

/// `LEADSHEET_LOG_DIR` puts the log elsewhere (to try crash reports).
pub fn log_dir() -> PathBuf {
    std::env::var_os("LEADSHEET_LOG_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::paths::data_dir().join("logs"))
}

/// `LEADSHEET_CRASH_TEST=panic` or `abort` crashes the app a moment after it
/// opens, to try the crash report.
pub fn crash_test() -> Option<String> {
    std::env::var("LEADSHEET_CRASH_TEST")
        .ok()
        .filter(|v| !v.is_empty())
}

pub fn log_path() -> PathBuf {
    log_dir().join("leadsheet.log")
}

/// Marks a run as started; removed when the app quits properly.
fn running_marker() -> PathBuf {
    log_dir().join("running")
}

fn panic_file() -> PathBuf {
    log_dir().join("crash.txt")
}

fn signal_file() -> PathBuf {
    log_dir().join("signal.txt")
}

/// What went wrong last time, to offer as an issue.
#[derive(Debug, Clone)]
pub struct Report {
    /// One line, for the dialog and the issue's title.
    pub title: String,
    /// The whole report: what happened, where, the versions and the log's end.
    pub details: String,
}

/// Opens the log, installs the crash handlers, and returns the crash of the
/// previous run, if it crashed.
pub fn init() -> Option<Report> {
    let dir = log_dir();
    let _ = fs::create_dir_all(&dir);
    let previous_log = tail(&log_path(), 80);
    // The last run didn't quit properly: macOS will ask about its windows.
    let unclean = running_marker().exists();
    let report = previous_crash(&previous_log);

    let path = log_path();
    if fs::metadata(&path).is_ok_and(|m| m.len() > 1_000_000) {
        let _ = fs::rename(&path, dir.join("leadsheet.1.log"));
    }
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok();
    let _ = LOG.set(Mutex::new(file));
    info(format!(
        "Leadsheet {} started ({} {}, pid {})",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::process::id()
    ));
    if let Some(r) = &report {
        warn(format!("the previous run crashed: {}", r.title));
    }

    let _ = fs::write(running_marker(), format!("{}\n", now_secs()));
    #[cfg(target_os = "macos")]
    no_window_restore_prompt(unclean);
    install_panic_hook();
    #[cfg(unix)]
    signals::install(&signal_file());
    report
}

/// The app is quitting properly: no crash to report next time.
pub fn clean_exit() {
    info("quit");
    let _ = fs::remove_file(running_marker());
}

pub fn info(msg: impl AsRef<str>) {
    write("INFO", msg.as_ref());
}

pub fn warn(msg: impl AsRef<str>) {
    write("WARN", msg.as_ref());
}

pub fn error(msg: impl AsRef<str>) {
    write("ERROR", msg.as_ref());
}

fn write(level: &str, msg: &str) {
    let Some(lock) = LOG.get() else { return };
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(file) = guard.as_mut() {
        for (i, line) in msg.lines().enumerate() {
            let _ = if i == 0 {
                writeln!(file, "{} {level:5} {line}", timestamp(now_secs()))
            } else {
                writeln!(file, "                     {line}")
            };
        }
        let _ = file.flush();
    }
}

fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "(no message)".into());
        let place = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_default();
        let thread = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let backtrace = useful_frames(&std::backtrace::Backtrace::force_capture().to_string());
        let text =
            format!("panic: {message}\nat: {place}\nthread: {thread}\n\nbacktrace:\n{backtrace}");
        error(format!("panic at {place}: {message}"));
        let _ = fs::write(panic_file(), text);
        previous(info);
    }));
}

/// A backtrace without the frames of the panic machinery above the place
/// that panicked.
fn useful_frames(backtrace: &str) -> String {
    let lines: Vec<&str> = backtrace.lines().collect();
    let start = lines
        .iter()
        .rposition(|l| {
            l.contains("core::panicking::")
                || l.contains("std::panicking::")
                || l.contains("rust_begin_unwind")
                || l.contains("diagnostics::install_panic_hook")
        })
        .map_or(0, |i| i + 1);
    let mut out: Vec<&str> = lines[start..]
        .iter()
        .copied()
        .filter(|l| !l.trim_start().starts_with("at /rustc/"))
        .collect();
    out.truncate(60);
    out.join("\n")
}

/// Reads what the previous run left: a panic, a fatal signal, or (macOS) the
/// system's crash report for a run that never quit.
fn previous_crash(previous_log: &str) -> Option<Report> {
    let marker = fs::read_to_string(running_marker()).ok();
    let started: u64 = marker
        .as_deref()
        .and_then(|m| m.trim().parse().ok())
        .unwrap_or(0);
    let panic = fs::read_to_string(panic_file()).ok();
    let signal = fs::read_to_string(signal_file()).ok();
    let system = if marker.is_some() {
        system_crash_report(started)
    } else {
        None
    };
    let (title, what) = if let Some(p) = &panic {
        let first = p.lines().next().unwrap_or("panic").to_string();
        (
            format!("Crash: {}", first.trim_start_matches("panic: ")),
            p.clone(),
        )
    } else if let Some(s) = &signal {
        let name = s.trim();
        let mut what = format!("The app was stopped by {name}.");
        if let Some(sys) = &system {
            what.push_str("\n\n");
            what.push_str(sys);
        }
        (format!("Crash: {name}"), what)
    } else if let Some(sys) = &system {
        let first = sys.lines().next().unwrap_or("crash").to_string();
        (format!("Crash: {first}"), sys.clone())
    } else {
        // Not quit properly but no sign of a crash (force-quit, shutdown).
        let _ = fs::remove_file(running_marker());
        return None;
    };
    // Keep the last report beside the log; clear the rest.
    for f in [panic_file(), signal_file(), running_marker()] {
        let _ = fs::remove_file(f);
    }
    let details = report_text(&what, previous_log);
    let _ = fs::write(log_dir().join("last-crash.txt"), &details);
    Some(Report {
        title: shorten(&title, 100),
        details,
    })
}

/// A report for a problem the app caught itself (a song that failed).
pub fn problem_report(title: &str, message: &str) -> Report {
    Report {
        title: shorten(&format!("{title}: {}", first_line(message)), 100),
        details: report_text(message, &tail(&log_path(), 60)),
    }
}

fn first_line(s: &str) -> &str {
    s.lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim()
}

fn report_text(what: &str, log: &str) -> String {
    let text = format!(
        "Leadsheet {} on {} ({})\n\n{what}\n\nThe log's last lines:\n{log}",
        env!("CARGO_PKG_VERSION"),
        os_version(),
        std::env::consts::ARCH,
    );
    private(&text)
}

/// The home folder shows as "~", so a report doesn't carry the user's name.
fn private(text: &str) -> String {
    match std::env::var("HOME") {
        Ok(home) if home.len() > 1 => text.replace(&home, "~"),
        _ => text.to_string(),
    }
}

/// The GitHub page for a new issue with the report filled in; nothing is sent
/// until the user presses Submit there.
pub fn issue_url(report: &Report) -> String {
    let head = "**What happened**\n\nLeadsheet reported this problem. If you remember what you were doing (a song, a link, a setting), please add it here:\n\n\n";
    let mut details = report.details.clone();
    loop {
        let body = format!(
            "{head}<details><summary>Report</summary>\n\n```\n{details}\n```\n</details>\n"
        );
        let url = format!(
            "{ISSUES}?title={}&body={}",
            encode(&report.title),
            encode(&body)
        );
        if url.len() <= MAX_URL || details.len() < 200 {
            return url;
        }
        // Drop from the middle: the start says what happened, the end is the
        // log right before it.
        let keep = details.len() * 3 / 4;
        let front: String = details.chars().take(keep / 2).collect();
        let back: String = details
            .chars()
            .rev()
            .take(keep / 2)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        details = format!("{front}\n…\n{back}");
    }
}

/// Percent-encoding for a URL's query.
fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn shorten(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}

/// The last `n` lines of a file.
fn tail(path: &Path, n: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

fn os_version() -> String {
    if cfg!(target_os = "macos") {
        let v = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        format!("macOS {v}")
    } else if cfg!(target_os = "linux") {
        fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|t| {
                t.lines()
                    .find_map(|l| l.strip_prefix("PRETTY_NAME="))
                    .map(|v| v.trim_matches('"').to_string())
            })
            .unwrap_or_else(|| "Linux".into())
    } else {
        std::env::consts::OS.to_string()
    }
}

/// macOS writes a report (`.ips`) for every app that crashes. The newest one
/// for Leadsheet since `since`, summarised: the exception and the crashed
/// thread's frames.
fn system_crash_report(since: u64) -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join("Library/Logs/DiagnosticReports");
    let newest = fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_lowercase();
            name.starts_with("leadsheet") && name.ends_with(".ips")
        })
        .filter_map(|e| {
            let modified = e.metadata().ok()?.modified().ok()?;
            let secs = modified.duration_since(UNIX_EPOCH).ok()?.as_secs();
            (secs + 5 >= since).then_some((secs, e.path()))
        })
        .max_by_key(|(secs, _)| *secs)?
        .1;
    let text = fs::read_to_string(&newest).ok()?;
    // A JSON header line, then the report as JSON.
    let body = text.split_once('\n').map(|(_, b)| b)?;
    let json: serde_json::Value = serde_json::from_str(body).ok()?;
    let exc = &json["exception"];
    let mut out = format!(
        "{} ({})",
        exc["type"].as_str().unwrap_or("crash"),
        exc["signal"].as_str().unwrap_or("")
    );
    if let Some(reason) = json["termination"]["indicator"].as_str() {
        out.push_str(&format!("\n{reason}"));
    }
    let images = json["usedImages"].as_array();
    let faulting = json["faultingThread"].as_u64().unwrap_or(0) as usize;
    if let Some(frames) = json["threads"][faulting]["frames"].as_array() {
        out.push_str(&format!("\n\nCrashed thread ({faulting}):"));
        for (i, f) in frames.iter().take(25).enumerate() {
            let image = f["imageIndex"]
                .as_u64()
                .and_then(|n| images.and_then(|a| a.get(n as usize)))
                .and_then(|img| img["name"].as_str())
                .unwrap_or("?");
            let symbol = format!(
                "{:#}",
                rustc_demangle::demangle(f["symbol"].as_str().unwrap_or(""))
            );
            out.push_str(&format!("\n{i:2} {image:24} {symbol}"));
        }
    }
    out.push_str(&format!(
        "\n\n(from {})",
        newest.file_name().unwrap_or_default().to_string_lossy()
    ));
    Some(out)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// "2026-12-17T09:41:05Z", without a date library.
fn timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil-from-days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// After a crash macOS offers to reopen the app's windows; Leadsheet has
/// nothing to restore and shows its own report instead, so it says no for
/// good: a user default of the app's bundle. After an unclean quit it is
/// written before the app starts (AppKit asks while launching); otherwise in
/// the background, ready for a later crash.
#[cfg(target_os = "macos")]
fn no_window_restore_prompt(now: bool) {
    let Some(id) = bundle_id() else { return };
    let write = move || {
        let _ = std::process::Command::new("defaults")
            .args(["write", &id, "ApplePersistenceIgnoreState", "-bool", "YES"])
            .output();
    };
    if now {
        write();
    } else {
        std::thread::spawn(write);
    }
}

/// The identifier in the bundle's Info.plist, when running from a bundle.
#[cfg(target_os = "macos")]
fn bundle_id() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let plist = fs::read_to_string(exe.parent()?.parent()?.join("Info.plist")).ok()?;
    let after = plist.split("<key>CFBundleIdentifier</key>").nth(1)?;
    let id = after
        .split("<string>")
        .nth(1)?
        .split("</string>")
        .next()?
        .trim();
    id.starts_with("com.seba2390.leadsheet")
        .then(|| id.to_string())
}

/// A fatal signal (a crash in native code) is written down before the
/// process ends, with only what a signal handler may safely do.
#[cfg(unix)]
mod signals {
    use std::ffi::CString;
    use std::path::Path;
    use std::sync::OnceLock;

    static PATH: OnceLock<CString> = OnceLock::new();
    const SIGNALS: [(libc::c_int, &[u8]); 5] = [
        (libc::SIGSEGV, b"SIGSEGV (bad memory access)\n"),
        (libc::SIGBUS, b"SIGBUS (bad memory access)\n"),
        (libc::SIGILL, b"SIGILL (illegal instruction)\n"),
        (libc::SIGFPE, b"SIGFPE (arithmetic error)\n"),
        (libc::SIGABRT, b"SIGABRT (aborted)\n"),
    ];

    pub fn install(path: &Path) {
        let Ok(c) = CString::new(path.to_string_lossy().as_bytes()) else {
            return;
        };
        let _ = PATH.set(c);
        for (sig, _) in SIGNALS {
            // SAFETY: installs a handler that only calls async-signal-safe
            // functions; SA_RESETHAND restores the default, so re-raising
            // ends the process as it would have ended.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = handler as *const () as usize;
                action.sa_flags = libc::SA_RESETHAND | libc::SA_ONSTACK;
                libc::sigemptyset(&mut action.sa_mask);
                libc::sigaction(sig, &action, std::ptr::null_mut());
            }
        }
    }

    extern "C" fn handler(sig: libc::c_int) {
        if let Some(path) = PATH.get() {
            let text = SIGNALS
                .iter()
                .find(|(s, _)| *s == sig)
                .map_or(&b"a fatal signal\n"[..], |(_, t)| t);
            // SAFETY: open, write, close and raise are async-signal-safe.
            unsafe {
                let fd = libc::open(
                    path.as_ptr(),
                    libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
                    0o644,
                );
                if fd >= 0 {
                    libc::write(fd, text.as_ptr().cast(), text.len());
                    libc::close(fd);
                }
                libc::raise(sig);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps() {
        assert_eq!(timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(timestamp(1_797_500_000), "2026-12-17T09:33:20Z");
    }

    #[test]
    fn issue_links_fit() {
        let r = Report {
            title: "Crash: boom".into(),
            details: "x".repeat(40_000),
        };
        let url = issue_url(&r);
        assert!(url.len() <= MAX_URL, "{}", url.len());
        assert!(url.starts_with(ISSUES));
        assert_eq!(encode("a b/ü"), "a%20b%2F%C3%BC");
    }
}
