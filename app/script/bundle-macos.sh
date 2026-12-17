#!/usr/bin/env bash
# Wrap a built binary in a macOS app bundle, with the pipeline's code inside.
#   cargo build --profile local && script/bundle-macos.sh target/local/leadsheet
set -euo pipefail
cd "$(dirname "$0")/.."
bin="${1:-target/local/leadsheet}"
app="$(dirname "$bin")/Leadsheet.app"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/engine/leadsheet/data"
cp "$bin" "$app/Contents/MacOS/leadsheet"
cp assets/icon.icns "$app/Contents/Resources/Leadsheet.icns"
cp ../leadsheet/*.py "$app/Contents/Resources/engine/leadsheet/"
cp ../leadsheet/data/*.json ../leadsheet/data/*.pt "$app/Contents/Resources/engine/leadsheet/data/"
cp ../requirements.txt ../requirements-madmom.txt ../requirements-basic-pitch.txt "$app/Contents/Resources/engine/"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Leadsheet</string>
  <key>CFBundleDisplayName</key><string>Leadsheet</string>
  <key>CFBundleIdentifier</key><string>com.seba2390.leadsheet</string>
  <key>CFBundleExecutable</key><string>leadsheet</string>
  <key>CFBundleIconFile</key><string>Leadsheet</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.music</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
</dict></plist>
PLIST
codesign --force --deep --sign - "$app" 2>/dev/null || true
echo "$app"
