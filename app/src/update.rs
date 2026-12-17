//! New versions, as in Pistachio: at launch the app asks GitHub for the newest
//! release, offers it in a dialog, and on Download fetches it. On macOS the new
//! Leadsheet.app replaces this one and a restart opens it; on Linux the package
//! for this system (.deb, .rpm or .tar.gz) is saved to Downloads and opened.

use std::path::{Path, PathBuf};
use std::process::Command;

const API: &str = "https://api.github.com/repos/seba2390/guitar-leadsheet/releases/latest";

/// The newest release on GitHub, with the download meant for this computer.
#[derive(Debug, Clone)]
pub struct Release {
    pub version: String,
    /// What changed, from the release's description.
    pub notes: String,
    pub page: String,
    pub asset: Option<Asset>,
}

#[derive(Debug, Clone)]
pub struct Asset {
    pub name: String,
    pub url: String,
    pub size: u64,
}

/// What a finished download leaves.
#[derive(Debug, Clone)]
pub enum Installed {
    /// The new app is in place of this one: restart to use it.
    Replaced(PathBuf),
    /// The download is saved here for the user to open.
    Saved(PathBuf),
}

/// This copy's version. `LEADSHEET_AS_VERSION` pretends to be another, to try
/// the update dialog.
pub fn current() -> String {
    std::env::var("LEADSHEET_AS_VERSION").unwrap_or_else(|_| env!("CARGO_PKG_VERSION").into())
}

/// Whether to look for a new version at launch: release builds do, and any
/// build pretending to be another version.
pub fn checks_at_launch() -> bool {
    option_env!("LEADSHEET_RELEASE").is_some() || std::env::var_os("LEADSHEET_AS_VERSION").is_some()
}

/// Whether version `a` is newer than `b` ("0.1.10" > "0.1.9").
pub fn newer(a: &str, b: &str) -> bool {
    let parse = |v: &str| {
        v.split('.')
            .map(|n| n.parse::<u64>().unwrap_or(0))
            .collect::<Vec<_>>()
    };
    parse(a) > parse(b)
}

/// Asks GitHub for the newest release. Uses curl, which macOS and Linux have.
pub fn latest() -> anyhow::Result<Release> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            "15",
            "-H",
            "Accept: application/vnd.github+json",
            API,
        ])
        .output()?;
    anyhow::ensure!(out.status.success(), "couldn't reach GitHub");
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let tag = json["tag_name"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("no release found"))?;
    let assets: Vec<Asset> = json["assets"]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(|a| {
                    Some(Asset {
                        name: a["name"].as_str()?.to_string(),
                        url: a["browser_download_url"].as_str()?.to_string(),
                        size: a["size"].as_u64().unwrap_or(0),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Release {
        version: tag.trim_start_matches('v').to_string(),
        notes: plain_notes(json["body"].as_str().unwrap_or("")),
        page: json["html_url"]
            .as_str()
            .unwrap_or(crate::menu::RELEASES)
            .to_string(),
        asset: pick_asset(&assets),
    })
}

/// The release notes as plain lines: Markdown marks, links and tables dropped.
fn plain_notes(body: &str) -> String {
    let mut lines = Vec::new();
    let mut code = false;
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            code = !code;
            continue;
        }
        if code || t.starts_with('|') || t.starts_with('<') {
            continue;
        }
        let heading = t.starts_with('#');
        let t = t.trim_start_matches('#').trim();
        // How to install is for the release page; the app installs it itself.
        if heading && t == "Install" {
            break;
        }
        let t = t
            .strip_prefix("- ")
            .or_else(|| t.strip_prefix("* "))
            .map_or_else(|| t.to_string(), |rest| format!("• {rest}"));
        let t = unlink(&t.replace("**", "").replace('`', ""));
        if t.is_empty() && lines.last().is_none_or(|l: &String| l.is_empty()) {
            continue;
        }
        lines.push(t);
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

/// "[text](url)" becomes "text".
fn unlink(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find("](").map(|i| open + i) else {
            break;
        };
        let Some(end) = rest[close..].find(')').map(|i| close + i) else {
            break;
        };
        out.push_str(&rest[..open]);
        out.push_str(&rest[open + 1..close]);
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

/// The download for this computer: the macOS zip, or the Linux package its
/// package manager installs (a .deb or .rpm when the app came as one).
fn pick_asset(assets: &[Asset]) -> Option<Asset> {
    let find = |pred: &dyn Fn(&str) -> bool| assets.iter().find(|a| pred(&a.name)).cloned();
    if cfg!(target_os = "macos") {
        return find(&|n| n.ends_with("-macos-universal.zip"));
    }
    if !cfg!(target_os = "linux") {
        return None;
    }
    let arm = cfg!(target_arch = "aarch64");
    let packaged = std::env::current_exe()
        .map(|exe| exe.starts_with("/usr"))
        .unwrap_or(false);
    let has = |tool: &str| Path::new("/usr/bin").join(tool).exists();
    if packaged && has("dpkg") {
        let arch = if arm { "_arm64.deb" } else { "_amd64.deb" };
        if let Some(a) = find(&|n| n.ends_with(arch)) {
            return Some(a);
        }
    }
    if packaged && has("rpm") {
        let arch = if arm { ".aarch64.rpm" } else { ".x86_64.rpm" };
        if let Some(a) = find(&|n| n.ends_with(arch)) {
            return Some(a);
        }
    }
    let arch = if arm {
        "-linux-aarch64.tar.gz"
    } else {
        "-linux-x86_64.tar.gz"
    };
    find(&|n| n.ends_with(arch))
}

/// Where downloads go while they arrive.
pub fn staging() -> PathBuf {
    crate::paths::data_dir().join("updates")
}

/// The bundle this copy runs from, when it is one (not a development build).
fn this_bundle() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let bundle = exe.parent()?.parent()?.parent()?;
    (bundle.extension().is_some_and(|e| e == "app") && option_env!("LEADSHEET_RELEASE").is_some())
        .then(|| bundle.to_path_buf())
}

/// Downloads the release's file (its progress shows as the file grows in
/// `staging()`), then puts it to use.
pub fn install(asset: &Asset) -> anyhow::Result<Installed> {
    let dir = staging();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let file = dir.join(&asset.name);
    let status = Command::new("curl")
        .args(["-fsSL", "--retry", "2", "-o"])
        .arg(&file)
        .arg(&asset.url)
        .status()?;
    anyhow::ensure!(status.success(), "the download from GitHub failed");
    // When macOS won't let it change the app, the zip goes to Downloads.
    if cfg!(target_os = "macos")
        && let Some(bundle) = this_bundle()
        && let Ok(placed) = replace_bundle(&file, &dir, &bundle)
    {
        return Ok(Installed::Replaced(placed));
    }
    save_to_downloads(&file).map(Installed::Saved)
}

/// Unpacks the new Leadsheet.app and swaps it in for this one.
fn replace_bundle(zip: &Path, dir: &Path, bundle: &Path) -> anyhow::Result<PathBuf> {
    let unpacked = dir.join("unpacked");
    let status = Command::new("ditto")
        .args(["-x", "-k"])
        .arg(zip)
        .arg(&unpacked)
        .status()?;
    anyhow::ensure!(status.success(), "couldn't unpack the download");
    let new = unpacked.join("Leadsheet.app");
    anyhow::ensure!(
        new.join("Contents/MacOS/leadsheet").exists(),
        "the download has no Leadsheet.app in it"
    );
    let old = dir.join("Leadsheet-previous.app");
    let _ = std::fs::remove_dir_all(&old);
    // A move within one disk is instant; /Applications is usually on the
    // same disk as the data folder, and `mv` copies when it is not.
    let moved = Command::new("mv").arg(bundle).arg(&old).status()?;
    anyhow::ensure!(
        moved.success(),
        "couldn't replace {} (no permission to change it)",
        bundle.display()
    );
    let placed = Command::new("mv").arg(&new).arg(bundle).status()?;
    if !placed.success() {
        let _ = Command::new("mv").arg(&old).arg(bundle).status();
        anyhow::bail!("couldn't put the new version in {}", bundle.display());
    }
    let _ = std::fs::remove_file(zip);
    let _ = std::fs::remove_dir_all(&unpacked);
    Ok(bundle.to_path_buf())
}

/// Moves the download to the Downloads folder.
fn save_to_downloads(file: &Path) -> anyhow::Result<PathBuf> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    let downloads = home.join("Downloads");
    std::fs::create_dir_all(&downloads)?;
    let name = file.file_name().unwrap_or_default();
    let target = downloads.join(name);
    if std::fs::rename(file, &target).is_err() {
        std::fs::copy(file, &target)?;
        let _ = std::fs::remove_file(file);
    }
    Ok(target)
}

/// How much of the download has arrived.
pub fn downloaded(asset: &Asset) -> u64 {
    std::fs::metadata(staging().join(&asset.name))
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Opens the new version once this one has quit.
pub fn relaunch(bundle: &Path) {
    let script = format!("sleep 1; open {}", shell_quote(&bundle.to_string_lossy()));
    let _ = Command::new("sh").arg("-c").arg(script).spawn();
}

/// Opens a saved package with the system's installer, or shows it.
pub fn open_saved(file: &Path) {
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let _ = Command::new(opener).arg(file).spawn();
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_versions() {
        assert!(newer("0.1.10", "0.1.9"));
        assert!(newer("0.2.0", "0.1.1"));
        assert!(!newer("0.1.1", "0.1.1"));
    }

    #[test]
    fn notes_are_plain() {
        let notes = plain_notes(
            "## What's new\n\n- **Faster** voicings, see [the README](https://x.y)\n\n| a | b |\n|---|---|\n\n## Install\n\n- brew\n",
        );
        assert_eq!(notes, "What's new\n\n• Faster voicings, see the README");
    }

    #[test]
    fn picks_this_platform() {
        let names = [
            "leadsheet-v0.1.1-linux-x86_64.tar.gz",
            "Leadsheet-v0.1.1-macos-universal.zip",
            "leadsheet_0.1.1-1_amd64.deb",
        ];
        let assets: Vec<Asset> = names
            .iter()
            .map(|n| Asset {
                name: n.to_string(),
                url: String::new(),
                size: 1,
            })
            .collect();
        let a = pick_asset(&assets);
        if cfg!(target_os = "macos") {
            assert_eq!(a.unwrap().name, names[1]);
        }
    }
}
