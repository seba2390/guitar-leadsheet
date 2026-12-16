# Leadsheet

Turn a song recording into a guitar lead sheet: key, tempo, chords with voicings, the strumming pattern and an engraved PDF. Drop an audio or video file, or paste a YouTube or Instagram link; only the sound is used. Everything runs on your computer.

## Install (macOS)

```bash
brew install --cask seba2390/tap/leadsheet
```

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
