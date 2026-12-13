#!/usr/bin/env bash
# Wrap the built binary in a minimal macOS app bundle.
#   cargo build --profile local && script/bundle-macos.sh local
set -euo pipefail
profile="${1:-local}"
cd "$(dirname "$0")/.."
app="target/$profile/Leadsheet.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "target/$profile/leadsheet" "$app/Contents/MacOS/leadsheet"
cp assets/icon.icns "$app/Contents/Resources/Leadsheet.icns"
cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Leadsheet</string>
  <key>CFBundleDisplayName</key><string>Leadsheet</string>
  <key>CFBundleIdentifier</key><string>com.seba2390.leadsheet</string>
  <key>CFBundleExecutable</key><string>leadsheet</string>
  <key>CFBundleIconFile</key><string>Leadsheet</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
</dict></plist>
EOF
echo "$app"
