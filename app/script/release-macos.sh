#!/usr/bin/env bash
# Build a universal (Apple Silicon + Intel) Leadsheet.app and zip it for a GitHub release.
#   script/release-macos.sh   ->  dist/Leadsheet-v<version>-macos-universal.zip
set -euo pipefail
cd "$(dirname "$0")/.."
version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
for target in aarch64-apple-darwin x86_64-apple-darwin; do
  LEADSHEET_RELEASE=1 cargo build --release --target "$target"
done
mkdir -p dist/universal
lipo -create -output dist/universal/leadsheet \
  target/aarch64-apple-darwin/release/leadsheet target/x86_64-apple-darwin/release/leadsheet
app="$(script/bundle-macos.sh dist/universal/leadsheet)"
zip="dist/Leadsheet-v$version-macos-universal.zip"
rm -f "$zip"
ditto -c -k --keepParent "$app" "$zip"
shasum -a 256 "$zip"
