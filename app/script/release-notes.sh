#!/usr/bin/env bash
# Prints the GitHub release notes (Markdown) for a version: its section of CHANGELOG.md, then how
# to install it. The app's update dialog shows the part before "Install".
# Usage: app/script/release-notes.sh 0.2.0
set -euo pipefail
version="${1:?usage: app/script/release-notes.sh <version>}"
cd "$(dirname "$0")/../.."
changes="$(awk -v heading="## [$version]" '
  index($0, heading) == 1 { on = 1; next }
  on && (/^## / || /^\[[^]]+\]: /) { exit }
  on' CHANGELOG.md)"
[[ -n "${changes//[[:space:]]/}" ]] || { echo "CHANGELOG.md has no section for $version" >&2; exit 1; }
cat <<NOTES
## What's new in $version
$changes

## Install

Already using Leadsheet? Press **Download** when it offers $version (or Leadsheet > Check for Updates…).

- **macOS** with [Homebrew](https://brew.sh): \`brew install --cask seba2390/tap/leadsheet\` (or \`brew upgrade --cask leadsheet\`). Or download \`Leadsheet-v$version-macos-universal.zip\`, unzip it and move \`Leadsheet.app\` to Applications; it isn't notarized yet, so allow its first launch once with \`xattr -dr com.apple.quarantine /Applications/Leadsheet.app\`.
- **Linux (x86_64 and ARM64):**
  - Debian, Ubuntu 24.04 or newer: \`sudo apt install ./leadsheet_$version-1_amd64.deb\` (ARM: \`_arm64.deb\`)
  - Fedora and other RPM-based systems: \`sudo dnf install ./leadsheet-$version-1.x86_64.rpm\` (ARM: \`.aarch64.rpm\`)
  - Anything else: unpack \`leadsheet-v$version-linux-x86_64.tar.gz\` (ARM: \`linux-aarch64\`) and run \`./install.sh\`.

On first launch Leadsheet downloads its engine and models once (about 2 GB).
NOTES
