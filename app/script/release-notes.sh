#!/usr/bin/env bash
# Prints the GitHub release notes (Markdown) for a version: its section of CHANGELOG.md, then how
# to install it. With a second version, the last one published, the sections of any versions in
# between (tagged but never published) come too. The app's update dialog shows the part before
# "Install". Usage: app/script/release-notes.sh 0.2.0 [0.1.9]
set -euo pipefail
version="${1:?usage: app/script/release-notes.sh <version> [<last published version>]}"
since="${2:-}"
cd "$(dirname "$0")/../.."
section() {
  awk -v heading="## [$1]" '
    index($0, heading) == 1 { on = 1; next }
    on && (/^## / || /^\[[^]]+\]: /) { exit }
    on' CHANGELOG.md
}
changes="$(section "$version")"
[[ -n "${changes//[[:space:]]/}" ]] || { echo "CHANGELOG.md has no section for $version" >&2; exit 1; }
earlier=""
if [[ -n "$since" ]]; then
  for v in $(grep -oE '^## \[[0-9]+\.[0-9]+\.[0-9]+\]' CHANGELOG.md | tr -d '#[] '); do
    [[ "$v" == "$version" || "$v" == "$since" ]] && continue
    # Newer than the last published one and older than this one.
    if [[ "$(printf '%s\n%s\n' "$since" "$v" | sort -V | tail -1)" == "$v" &&
          "$(printf '%s\n%s\n' "$version" "$v" | sort -V | tail -1)" == "$version" ]]; then
      earlier+=$'\n'"## What's new in $v"$'\n'"$(section "$v")"$'\n'
    fi
  done
fi
cat <<NOTES
## What's new in $version
$changes
$earlier
## Install

Already using Leadsheet? Press **Download** when it offers $version (or Leadsheet > Check for Updates…).

- **macOS** with [Homebrew](https://brew.sh): \`brew install --cask seba2390/tap/leadsheet\` (or \`brew upgrade --cask leadsheet\`). Or download \`Leadsheet-v$version-macos-universal.zip\`, unzip it and move \`Leadsheet.app\` to Applications; it isn't notarized yet, so allow its first launch once with \`xattr -dr com.apple.quarantine /Applications/Leadsheet.app\`.
- **Linux (x86_64 and ARM64):**
  - Debian, Ubuntu 24.04 or newer: \`sudo apt install ./leadsheet_$version-1_amd64.deb\` (ARM: \`_arm64.deb\`)
  - Fedora and other RPM-based systems: \`sudo dnf install ./leadsheet-$version-1.x86_64.rpm\` (ARM: \`.aarch64.rpm\`)
  - Anything else: unpack \`leadsheet-v$version-linux-x86_64.tar.gz\` (ARM: \`linux-aarch64\`) and run \`./install.sh\`.

On first launch Leadsheet downloads its engine and models once (about 2 GB).
NOTES
