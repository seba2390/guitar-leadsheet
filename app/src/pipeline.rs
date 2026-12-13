//! Runs the Python pipeline (`python -m leadsheet`) and streams its progress.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

pub const STAGES: [&str; 5] = [
    "Separating voice and guitar",
    "Finding tempo, beats and key",
    "Transcribing the guitar",
    "Naming chords and voicings",
    "Engraving the sheet",
];

pub enum Event {
    /// A stage started (0-based).
    Stage(usize),
    /// Finished; the folder with `analysis.json` and `leadsheet.pdf`.
    Done(PathBuf),
    Failed(String),
}

/// The repository root: `LEADSHEET_HOME`, or the folder this app was built from.
pub fn repo_root() -> PathBuf {
    std::env::var_os("LEADSHEET_HOME").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap_or(Path::new(".")).to_path_buf(),
        PathBuf::from,
    )
}

/// The checkout this app runs from, when it does (a development build).
pub fn checkout() -> Option<PathBuf> {
    let root = repo_root();
    (root.join(".git").exists() && root.join("leadsheet").join("__main__.py").exists()).then_some(root)
}

/// The pipeline's Python: `LEADSHEET_PYTHON`, or the repository's `.venv`.
fn python(root: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("LEADSHEET_PYTHON") {
        return PathBuf::from(p);
    }
    if cfg!(windows) {
        root.join(".venv").join("Scripts").join("python.exe")
    } else {
        root.join(".venv").join("bin").join("python")
    }
}

/// "mas-que-nada" -> "Mas Que Nada"; names that already have capitals are kept.
pub fn pretty_title(stem: &str) -> String {
    let spaced = stem.replace(['-', '_'], " ");
    if spaced.chars().any(char::is_uppercase) {
        return spaced;
    }
    spaced
        .split_whitespace()
        .map(|w| {
            let mut c = w.chars();
            c.next().map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Starts the pipeline on a background thread; events arrive on `tx`.
pub fn run(input: PathBuf, tx: async_channel::Sender<Event>) {
    std::thread::spawn(move || {
        let result = run_blocking(&input, &tx);
        let event = match result {
            Ok(dir) => Event::Done(dir),
            Err(e) => Event::Failed(format!("{e:#}")),
        };
        let _ = tx.send_blocking(event);
    });
}

fn run_blocking(input: &Path, tx: &async_channel::Sender<Event>) -> anyhow::Result<PathBuf> {
    let root = repo_root();
    let work = crate::paths::library_dir();
    let stem = input
        .file_stem()
        .ok_or_else(|| anyhow::anyhow!("not a file: {}", input.display()))?
        .to_string_lossy()
        .into_owned();
    let py = python(&root);
    let mut child = Command::new(&py)
        .args(["-u", "-m", "leadsheet"])
        .arg(input)
        .arg("--title")
        .arg(pretty_title(&stem))
        .arg("--work")
        .arg(&work)
        .current_dir(&root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| anyhow::anyhow!("couldn't start {}: {e}", py.display()))?;

    // Keep the last lines of stderr to explain a failure.
    let tail = Arc::new(Mutex::new(VecDeque::<String>::new()));
    let stderr = child.stderr.take();
    let tail_writer = Arc::clone(&tail);
    let err_thread = std::thread::spawn(move || {
        if let Some(stderr) = stderr {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let mut t = tail_writer.lock().unwrap_or_else(|e| e.into_inner());
                t.push_back(line);
                if t.len() > 12 {
                    t.pop_front();
                }
            }
        }
    });

    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            // "3/5 transcribing guitar notes (Basic Pitch)"
            if let Some((n, _)) = line.split_once('/') {
                if let Ok(n) = n.trim().parse::<usize>() {
                    let _ = tx.send_blocking(Event::Stage(n.saturating_sub(1)));
                }
            }
        }
    }
    let status = child.wait()?;
    let _ = err_thread.join();
    if !status.success() {
        let t = tail.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::bail!("{}", t.iter().cloned().collect::<Vec<_>>().join("\n"));
    }
    Ok(work.join(stem))
}
