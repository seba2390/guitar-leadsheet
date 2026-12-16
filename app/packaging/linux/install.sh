#!/usr/bin/env sh
# Installs Leadsheet for the current user (no root needed):
#   ~/.local/bin/leadsheet, its engine code, its icon and a launcher entry.
# Run from the unpacked release folder:  ./install.sh      Remove with:  ./install.sh --uninstall
set -eu

here="$(cd "$(dirname "$0")" && pwd)"
bin="${XDG_BIN_HOME:-$HOME/.local/bin}"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
# The app finds its engine code at ../share/leadsheet/engine, next to its bin folder.
engine="$(dirname "$bin")/share/leadsheet/engine"
icon="$data/icons/hicolor/512x512/apps/leadsheet.png"
desktop="$data/applications/leadsheet.desktop"

if [ "${1:-}" = "--uninstall" ]; then
    rm -rf "$bin/leadsheet" "$engine" "$icon" "$desktop"
    echo "Leadsheet removed. Its models and library stay in ~/.local/share/Leadsheet."
    exit 0
fi

mkdir -p "$bin" "$engine" "$(dirname "$icon")" "$(dirname "$desktop")"
install -m 755 "$here/leadsheet" "$bin/leadsheet"
rm -rf "$engine" && cp -R "$here/engine" "$engine"
install -m 644 "$here/leadsheet.png" "$icon"
sed "s|^Exec=.*|Exec=$bin/leadsheet|" "$here/leadsheet.desktop" > "$desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$data/applications" || true

echo "Leadsheet installed to $bin/leadsheet (find \"Leadsheet\" in your app launcher)."
case ":$PATH:" in
    *":$bin:"*) ;;
    *) echo "Note: $bin is not on your PATH; add it to run leadsheet from a terminal." ;;
esac
missing=""
for tool in ffmpeg lilypond git cc; do command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"; done
command -v python3.11 >/dev/null 2>&1 || command -v python3.12 >/dev/null 2>&1 || command -v python3.10 >/dev/null 2>&1 || missing="$missing python3.10-3.12"
[ -n "$missing" ] && echo "Note: Leadsheet also needs:$missing (and Python's venv and headers). Install them with your package manager."
exit 0
