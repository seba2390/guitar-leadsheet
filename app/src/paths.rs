//! Where things live on each platform.

use std::path::PathBuf;

fn home() -> PathBuf {
    std::env::home_dir().unwrap_or_else(|| PathBuf::from("."))
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Settings: `~/Library/Application Support/Leadsheet`, `%APPDATA%\Leadsheet`
/// or `$XDG_CONFIG_HOME/leadsheet`.
pub fn config_dir() -> PathBuf {
    if cfg!(target_os = "macos") {
        home().join("Library/Application Support/Leadsheet")
    } else if cfg!(windows) {
        env_dir("APPDATA").unwrap_or_else(home).join("Leadsheet")
    } else {
        env_dir("XDG_CONFIG_HOME")
            .unwrap_or_else(|| home().join(".config"))
            .join("leadsheet")
    }
}

/// The copy of the browser's sign-in, when the user has it remembered. Only the engine
/// reads and writes it.
pub fn sign_in_file() -> PathBuf {
    config_dir().join("sign-in.txt")
}

/// Deletes the remembered sign-in. Without one there is nothing to do.
pub fn forget_sign_in() -> std::io::Result<()> {
    match std::fs::remove_file(sign_in_file()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Bulky data (the engine, the library): `~/Library/Application Support/Leadsheet`,
/// `%LOCALAPPDATA%\Leadsheet` or `$XDG_DATA_HOME/leadsheet`.
pub fn data_dir() -> PathBuf {
    if cfg!(target_os = "macos") {
        config_dir()
    } else if cfg!(windows) {
        env_dir("LOCALAPPDATA")
            .unwrap_or_else(home)
            .join("Leadsheet")
    } else {
        env_dir("XDG_DATA_HOME")
            .unwrap_or_else(|| home().join(".local/share"))
            .join("leadsheet")
    }
}

/// The finished songs: `LEADSHEET_LIBRARY`, the checkout's `work/` when run
/// from a checkout, or `library/` in the data folder.
pub fn library_dir() -> PathBuf {
    if let Some(dir) = env_dir("LEADSHEET_LIBRARY") {
        return dir;
    }
    match crate::pipeline::checkout() {
        Some(root) => root.join("work"),
        None => data_dir().join("library"),
    }
}
