#!/usr/bin/env bash
# Sets the app's version for a release: app/Cargo.toml, app/Cargo.lock and the versioned install
# commands in README.md. Usage: app/script/set-version.sh 0.2.0   (then update CHANGELOG.md)
set -euo pipefail
new="${1:?usage: app/script/set-version.sh <version>}"
app="$(cd "$(dirname "$0")/.." && pwd)"
root="$(dirname "$app")"
old="$(grep -m1 '^version = ' "$app/Cargo.toml" | cut -d'"' -f2)"
if [[ "$old" != "$new" ]]; then
  sed -i.bak "s/^version = \"$old\"/version = \"$new\"/" "$app/Cargo.toml"
  rm -f "$app/Cargo.toml.bak"
  (cd "$app" && cargo update -w -q)
fi
# Only the release download links in the README (other mentions of a version are left alone).
# They name the newest release, which may be older than Cargo.toml's version.
linked="$(grep -o 'releases/download/v[0-9.]*/' "$root/README.md" | head -1 | sed 's|releases/download/v||; s|/$||')"
if [[ -n "$linked" && "$linked" != "$new" ]]; then
  sed -i.bak "/releases\/download\//s/$(printf '%s' "$linked" | sed 's/\./\\./g')/$new/g" "$root/README.md"
  rm -f "$root/README.md.bak"
fi
echo "$old -> $new (app/Cargo.toml, app/Cargo.lock, README.md)"
grep -n "releases/download/" "$root/README.md" || true
