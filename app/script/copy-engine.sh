#!/usr/bin/env bash
# Copies the engine as the app ships it, without tests, into a folder: copy-engine.sh DEST
set -euo pipefail
from="$(cd "$(dirname "$0")/../.." && pwd)"
to="$1/leadsheet"
mkdir -p "$to/data"
cp "$from"/leadsheet/*.py "$to/"
for package in "$from"/leadsheet/*/__init__.py; do
  name="$(basename "$(dirname "$package")")"
  if [ "$name" != tests ]; then
    mkdir -p "$to/$name"
    cp "$from/leadsheet/$name"/*.py "$to/$name/"
  fi
done
cp "$from"/leadsheet/data/*.json "$from"/leadsheet/data/*.pt "$from"/leadsheet/data/*.npz "$to/data/"
cp "$from"/requirements.txt "$from"/requirements-madmom.txt "$1/"
