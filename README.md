<p align="center">
  <img src="app/assets/icon.png" width="112" alt="Leadsheet logo">
</p>

<h1 align="center">Leadsheet</h1>

<p align="center">
  Turn a song recording into a guitar lead sheet.
</p>

<p align="center">
  <a href="https://github.com/seba2390/guitar-leadsheet/releases/latest"><img src="https://img.shields.io/github/v/release/seba2390/guitar-leadsheet?style=flat-square&color=55705C&label=release" alt="Latest release"></a>
  <a href="https://github.com/seba2390/homebrew-tap"><img src="https://img.shields.io/badge/brew-seba2390%2Ftap-55705C?style=flat-square&logo=homebrew&logoColor=white" alt="Homebrew"></a>
  <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux-6E706B?style=flat-square" alt="Platforms: macOS and Linux">
  <img src="https://img.shields.io/badge/built%20with-Rust%20%2B%20Python-6E706B?style=flat-square" alt="Built with Rust and Python">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/seba2390/guitar-leadsheet?style=flat-square&color=6E706B" alt="License: MIT"></a>
</p>

Leadsheet finds the key, tempo, chords with voicings and the strumming pattern, and engraves them into a PDF. Drop an audio or video file, or paste a YouTube or Instagram link; only the sound is used. Everything runs on your computer.

## Install

- **macOS:**

  ```bash
  brew install --cask seba2390/tap/leadsheet
  ```

- **Linux (x86_64 and ARM64):** paste the command for your system into a terminal. It picks the
  right download for your processor.
  - Debian, Ubuntu 24.04 or newer:

    ```bash
    curl -fLO https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.0/leadsheet_0.1.0-1_$(dpkg --print-architecture).deb && sudo apt install ./leadsheet_0.1.0-1_$(dpkg --print-architecture).deb
    ```

  - Fedora and other RPM-based systems:

    ```bash
    sudo dnf install https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.0/leadsheet-0.1.0-1.$(uname -m).rpm
    ```

  - Any other distribution (installs for your user only, no root, and adds "Leadsheet" to your
    app launcher; you need Python 3.10–3.12 with venv and headers, ffmpeg, LilyPond 2.24+, git
    and a C compiler):

    ```bash
    curl -fL https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.0/leadsheet-v0.1.0-linux-$(uname -m).tar.gz | tar xz && leadsheet-v0.1.0-linux-$(uname -m)/install.sh
    ```

  Or download the files yourself from [Releases](https://github.com/seba2390/guitar-leadsheet/releases).

On first launch Leadsheet downloads its models once (about 2 GB).

## From source

```bash
brew install python@3.11 ffmpeg lilypond
python3.11 -m venv .venv
.venv/bin/pip install cython "numpy<2" "setuptools<81" wheel -r requirements.txt
.venv/bin/pip install --no-build-isolation -r requirements-madmom.txt
cd app && cargo run --release
```

The pipeline also runs on its own: `.venv/bin/python -m leadsheet song.mp3`. On Linux, the app needs `libfontconfig-dev`, `libxkbcommon-x11-dev` and `libx11-xcb-dev` to build.

## How it works

[Demucs](https://github.com/adefossez/demucs) isolates the guitar, [madmom](https://github.com/CPJKU/madmom) finds beats, key and chords, [Basic Pitch](https://github.com/spotify/basic-pitch) transcribes the notes, and [LilyPond](https://lilypond.org) engraves the sheet. Links are fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp). Results are a starting point: check them by ear. Only use links to recordings you're allowed to download.

## License

MIT. madmom's pretrained models are licensed CC BY-NC-SA 4.0, so their use is non-commercial.
