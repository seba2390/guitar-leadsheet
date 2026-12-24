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
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap_or(Path::new("."))
                .to_path_buf()
        },
        PathBuf::from,
    )
}

/// The checkout this app runs from, when it does (a development build).
/// Release builds (`LEADSHEET_RELEASE` set at build time) never use one.
pub fn checkout() -> Option<PathBuf> {
    source().filter(|root| root.join(".venv").exists())
}

/// The source tree this app was built from (or `LEADSHEET_HOME`), with or
/// without a `.venv`.
fn source() -> Option<PathBuf> {
    if option_env!("LEADSHEET_RELEASE").is_some() && std::env::var_os("LEADSHEET_HOME").is_none() {
        return None;
    }
    let root = repo_root();
    root.join("leadsheet")
        .join("__main__.py")
        .exists()
        .then_some(root)
}

/// The pipeline's code (`leadsheet/` and `requirements.txt`): the checkout, or
/// the copy inside the app (`Contents/Resources/engine` on macOS, `engine/`
/// beside the executable elsewhere).
pub fn code_dir() -> Option<PathBuf> {
    if let Some(root) = source() {
        return Some(root);
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    [
        dir.join("../Resources/engine"),
        dir.join("engine"),
        dir.join("../share/leadsheet/engine"),
    ]
    .into_iter()
    .find(|d| d.join("leadsheet").join("__main__.py").exists())
}

fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

/// The engine the app installs on first run.
fn engine_dir() -> PathBuf {
    crate::paths::data_dir().join("engine")
}

const READY: &str = "leadsheet-ready";

/// The pipeline's Python: `LEADSHEET_PYTHON`, the checkout's `.venv`, or the
/// installed engine. `None` until the engine is set up.
pub fn python() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LEADSHEET_PYTHON") {
        return Some(PathBuf::from(p));
    }
    if let Some(root) = checkout() {
        return Some(venv_python(&root.join(".venv")));
    }
    let engine = engine_dir();
    let py = venv_python(&engine);
    (py.exists() && built_for_this_version(&engine)).then_some(py)
}

/// What the engine is built from: the packages it installs. An engine built
/// from another list (by an older Leadsheet) is set up again.
fn recipe() -> Option<String> {
    let code = code_dir()?;
    let read = |f| std::fs::read_to_string(code.join(f)).ok();
    Some(read("requirements.txt")? + &read("requirements-madmom.txt")?)
}

fn built_for_this_version(engine: &Path) -> bool {
    std::fs::read_to_string(engine.join(READY)).is_ok_and(|built| Some(built) == recipe())
}

/// An engine from an older Leadsheet is there, and needs setting up again.
pub fn engine_outdated() -> bool {
    let engine = engine_dir();
    checkout().is_none() && engine.join(READY).exists() && !built_for_this_version(&engine)
}

pub fn engine_ready() -> bool {
    code_dir().is_some() && python().is_some()
}

/// `PATH` for the pipeline: apps started from the Dock or Finder do not get the
/// shell's, so Homebrew's folders (ffmpeg, LilyPond) are added.
fn child_path() -> std::ffi::OsString {
    let mut dirs: Vec<PathBuf> = [
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/home/linuxbrew/.linuxbrew/bin",
    ]
    .iter()
    .map(PathBuf::from)
    .filter(|d| d.is_dir())
    .collect();
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    std::env::join_paths(dirs).unwrap_or_default()
}

// ------------------------------------------------------------------ setup

pub const SETUP_STEPS: [&str; 4] = [
    "Creating a private Python environment",
    "Installing build tools",
    "Downloading the listening models",
    "Checking the installation",
];

pub enum SetupEvent {
    Step(usize),
    /// The latest line pip printed that says what it's doing.
    Line(String),
    Done,
    Failed(String),
}

/// A Python the engine can be built on: 3.11 works with every pinned package.
fn base_python() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LEADSHEET_BASE_PYTHON") {
        return Some(PathBuf::from(p));
    }
    let fixed = [
        "/opt/homebrew/opt/python@3.11/bin/python3.11",
        "/usr/local/opt/python@3.11/bin/python3.11",
        "/home/linuxbrew/.linuxbrew/opt/python@3.11/bin/python3.11",
    ];
    if let Some(p) = fixed.iter().map(PathBuf::from).find(|p| p.exists()) {
        return Some(p);
    }
    let path = child_path();
    for name in ["python3.11", "python3.12", "python3.10"] {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(if cfg!(windows) {
                format!("{name}.exe")
            } else {
                name.to_string()
            });
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Installs the engine in the data folder, on a background thread.
pub fn setup(tx: async_channel::Sender<SetupEvent>) {
    std::thread::spawn(move || {
        let event = match setup_blocking(&tx) {
            Ok(()) => SetupEvent::Done,
            Err(e) => {
                crate::diagnostics::error(format!("engine setup failed: {e:#}"));
                SetupEvent::Failed(format!("{e:#}"))
            }
        };
        let _ = tx.send_blocking(event);
    });
}

fn setup_blocking(tx: &async_channel::Sender<SetupEvent>) -> anyhow::Result<()> {
    let code =
        code_dir().ok_or_else(|| anyhow::anyhow!("the pipeline's code is missing from the app"))?;
    let base = base_python().ok_or_else(|| {
        anyhow::anyhow!(
            "Python 3.11 was not found. Install it with `brew install python@3.11` and try again."
        )
    })?;
    let engine = engine_dir();
    let _ = std::fs::remove_dir_all(&engine);
    if let Some(parent) = engine.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let step = |n| {
        let _ = tx.send_blocking(SetupEvent::Step(n));
    };
    step(0);
    stream(Command::new(&base).arg("-m").arg("venv").arg(&engine), tx)?;
    let py = venv_python(&engine);
    step(1);
    stream(
        Command::new(&py).args(["-m", "pip", "install", "--upgrade", "pip"]),
        tx,
    )?;
    stream(
        Command::new(&py).args([
            "-m",
            "pip",
            "install",
            "cython",
            "numpy<2",
            "setuptools<81",
            "wheel",
        ]),
        tx,
    )?;
    step(2);
    stream(
        Command::new(&py)
            .args(["-m", "pip", "install", "-r"])
            .arg(code.join("requirements.txt")),
        tx,
    )?;
    // madmom builds against the numpy and cython installed above.
    stream(
        Command::new(&py)
            .args(["-m", "pip", "install", "--no-build-isolation", "-r"])
            .arg(code.join("requirements-madmom.txt")),
        tx,
    )?;
    // The guitar and beat networks' weights, into the app's own models folder.
    stream(
        Command::new(&py)
            .args(["-m", "leadsheet.weights"])
            .env("TORCH_HOME", crate::components::torch_home())
            .current_dir(&code),
        tx,
    )?;
    // The default separation model, and the one that hears the guitar by itself.
    for id in ["htdemucs", "htdemucs_6s"] {
        stream(
            Command::new(&py)
                .args(["-c", &fetch_model_code(id)])
                .env("TORCH_HOME", crate::components::torch_home()),
            tx,
        )?;
    }
    step(3);
    stream(
        Command::new(&py)
            .args([
                "-c",
                "import demucs, madmom, beat_this, lv_chordia, soundfile, yt_dlp_ejs, deno; print('ok')",
            ])
            .current_dir(&code),
        tx,
    )?;
    let recipe = recipe().ok_or_else(|| anyhow::anyhow!("the engine's package list is missing"))?;
    std::fs::write(engine.join(READY), recipe)?;
    Ok(())
}

fn fetch_model_code(id: &str) -> String {
    format!(
        "from demucs.pretrained import get_model; get_model('{id}'); print('Successfully downloaded {id}')"
    )
}

/// Removes the installed engine (not the models or the library).
pub fn remove_engine() -> std::io::Result<()> {
    let dir = engine_dir();
    if dir.exists() {
        std::fs::remove_dir_all(dir)?;
    }
    Ok(())
}

/// Where the installed engine lives.
pub fn engine_path() -> PathBuf {
    engine_dir()
}

/// Downloads a separation model on a background thread; `Ok` or the error
/// arrives on `tx`.
pub fn download_model(id: &'static str, tx: async_channel::Sender<Result<(), String>>) {
    std::thread::spawn(move || {
        let result = (|| -> anyhow::Result<()> {
            let py = python().ok_or_else(|| anyhow::anyhow!("the engine is not set up yet"))?;
            let (dummy, _) = async_channel::unbounded();
            stream(
                Command::new(&py)
                    .args(["-c", &fetch_model_code(id)])
                    .env("TORCH_HOME", crate::components::torch_home()),
                &dummy,
            )
        })();
        match &result {
            Ok(()) => crate::diagnostics::info(format!("downloaded the {id} model")),
            Err(e) => {
                crate::diagnostics::error(format!("downloading the {id} model failed: {e:#}"))
            }
        }
        let _ = tx.send_blocking(result.map_err(|e| format!("{e:#}")));
    });
}

/// Runs `cmd`, passing on what it is doing; fails with its last lines.
fn stream(cmd: &mut Command, tx: &async_channel::Sender<SetupEvent>) -> anyhow::Result<()> {
    let mut child = cmd
        .env("PATH", child_path())
        .env("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let tail = Arc::new(Mutex::new(VecDeque::<String>::new()));
    let stderr = child.stderr.take();
    let tail_writer = Arc::clone(&tail);
    let err_thread = std::thread::spawn(move || {
        if let Some(stderr) = stderr {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let mut t = tail_writer.lock().unwrap_or_else(|e| e.into_inner());
                t.push_back(line);
                if t.len() > 40 {
                    t.pop_front();
                }
            }
        }
    });
    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let line = line.trim();
            let shown = [
                "Collecting ",
                "Downloading ",
                "Building wheel",
                "Installing collected",
                "Successfully",
            ]
            .iter()
            .any(|p| line.starts_with(p));
            if shown {
                let short: String = line.chars().take(90).collect();
                let _ = tx.send_blocking(SetupEvent::Line(short));
            }
        }
    }
    let status = child.wait()?;
    let _ = err_thread.join();
    if !status.success() {
        let t = tail.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::bail!("{}", t.iter().cloned().collect::<Vec<_>>().join("\n"));
    }
    Ok(())
}

/// "mas-que-nada" -> "Mas Que Nada"; names that already have capitals are kept.
pub fn pretty_title(stem: &str) -> String {
    // "Artist - Song" keeps its dash: the pipeline puts the artist under the title
    if let Some((artist, song)) = stem.split_once(" - ") {
        return format!("{} - {}", pretty_title(artist), pretty_title(song));
    }
    let spaced = stem.replace(['-', '_'], " ");
    if spaced.chars().any(char::is_uppercase) {
        return spaced;
    }
    spaced
        .split_whitespace()
        .map(|w| {
            let mut c = w.chars();
            c.next()
                .map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Starts the pipeline on a background thread; events arrive on `tx`.
/// What to transcribe: a file, or a YouTube / Instagram link.
pub enum Source {
    File(PathBuf),
    Link(String),
}

impl Source {
    pub fn label(&self) -> String {
        match self {
            Source::File(p) => p
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            Source::Link(url) => url
                .trim_start_matches("https://")
                .trim_start_matches("www.")
                .to_string(),
        }
    }
}

/// `browser`: read its sign-in cookies, for links that need it (Instagram).
/// `sign_in`: the file that keeps a copy of them, if the user wants one.
pub fn run(
    source: Source,
    browser: Option<String>,
    sign_in: Option<PathBuf>,
    options: crate::settings::Transcription,
    tx: async_channel::Sender<Event>,
) {
    std::thread::spawn(move || {
        let started = std::time::Instant::now();
        crate::diagnostics::info(format!(
            "transcribing {} (separation {}, detail {}, meter {}, tuning {}, capo {}, tab {}, device {})",
            source.label(),
            options.separation,
            options.detail,
            options.meter,
            options.tuning,
            options.capo,
            options.tab,
            options.device
        ));
        let result = run_blocking(
            &source,
            browser.as_deref(),
            sign_in.as_deref(),
            &options,
            &tx,
        );
        let event = match result {
            Ok(dir) => {
                crate::diagnostics::info(format!(
                    "done in {:.0} s: {}",
                    started.elapsed().as_secs_f64(),
                    dir.display()
                ));
                Event::Done(dir)
            }
            Err(e) => {
                crate::diagnostics::error(format!("transcription failed: {e:#}"));
                Event::Failed(format!("{e:#}"))
            }
        };
        let _ = tx.send_blocking(event);
    });
}

fn run_blocking(
    source: &Source,
    browser: Option<&str>,
    sign_in: Option<&Path>,
    options: &crate::settings::Transcription,
    tx: &async_channel::Sender<Event>,
) -> anyhow::Result<PathBuf> {
    let root =
        code_dir().ok_or_else(|| anyhow::anyhow!("the pipeline's code is missing from the app"))?;
    let py = python().ok_or_else(|| anyhow::anyhow!("the engine is not set up yet"))?;
    let work = crate::paths::library_dir();
    let mut cmd = Command::new(&py);
    cmd.args(["-u", "-m", "leadsheet"]);
    let mut result = None;
    match source {
        Source::File(input) => {
            let stem = input
                .file_stem()
                .ok_or_else(|| anyhow::anyhow!("not a file: {}", input.display()))?
                .to_string_lossy()
                .into_owned();
            cmd.arg(input).arg("--title").arg(pretty_title(&stem));
            result = Some(work.join(stem));
        }
        Source::Link(url) => {
            cmd.arg(url);
            if let Some(browser) = browser {
                cmd.arg("--cookies-from-browser").arg(browser);
                if let Some(file) = sign_in {
                    cmd.arg("--keep-sign-in").arg(file);
                }
            }
        }
    }
    let device = match options.device.as_str() {
        "cpu" => "cpu",
        "gpu" if cfg!(target_os = "macos") => "mps",
        "gpu" => "cuda",
        _ => "auto",
    };
    cmd.args(["--separation", &options.separation])
        .args(["--detail", &options.detail])
        .args(["--meter", &options.meter])
        .args(["--tuning", &options.tuning])
        .args(["--capo", &options.capo])
        .args(["--device", device]);
    cmd.arg(if options.tab { "--tab" } else { "--no-tab" });
    let mut child = cmd
        .arg("--work")
        .arg(&work)
        .current_dir(&root)
        .env("PATH", child_path())
        .env("TORCH_HOME", crate::components::torch_home())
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
                if t.len() > 40 {
                    t.pop_front();
                }
            }
        }
    });

    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            // "3/5 transcribing guitar notes"
            if let Some(dir) = line.strip_prefix("result: ") {
                result = Some(PathBuf::from(dir.trim()));
            }
            if let Some((n, _)) = line.split_once('/')
                && let Ok(n) = n.trim().parse::<usize>()
            {
                let _ = tx.send_blocking(Event::Stage(n.saturating_sub(1)));
            }
        }
    }
    let status = child.wait()?;
    let _ = err_thread.join();
    if !status.success() {
        let t = tail.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::bail!("{}", t.iter().cloned().collect::<Vec<_>>().join("\n"));
    }
    result.ok_or_else(|| anyhow::anyhow!("the pipeline didn't say where it put the result"))
}
