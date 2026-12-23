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

Leadsheet finds the key and mode, tempo, meter (including 6/8, swing and shuffle), chords with voicings, the strumming pattern and every note the guitar plays, and engraves them into a PDF: a header with the tuning, key, feel, tempo, chord shapes and strumming pattern, then the notes with the chord names above and the tab below. Drop an audio or video file, or paste a YouTube or Instagram link; only the sound is used. Everything runs on your computer.

Play the result in the app: the recording itself, a guitar playing the tab or a guitar strumming the chords, at any speed, with a metronome, and with just the bars you want to practise on repeat.

## Install

- **macOS:**

  ```bash
  brew install --cask seba2390/tap/leadsheet
  ```

- **Linux (x86_64 and ARM64):** paste the command for your system into a terminal. It picks the
  right download for your processor.
  - Debian, Ubuntu 24.04 or newer:

    ```bash
    curl -fLO https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.3/leadsheet_0.1.3-1_$(dpkg --print-architecture).deb && sudo apt install ./leadsheet_0.1.3-1_$(dpkg --print-architecture).deb
    ```

  - Fedora and other RPM-based systems:

    ```bash
    sudo dnf install https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.3/leadsheet-0.1.3-1.$(uname -m).rpm
    ```

  - Any other distribution (installs for your user only, no root, and adds "Leadsheet" to your
    app launcher; you need Python 3.10–3.12 with venv and headers, ffmpeg, LilyPond 2.24+, git
    and a C compiler):

    ```bash
    curl -fL https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.3/leadsheet-v0.1.3-linux-$(uname -m).tar.gz | tar xz && leadsheet-v0.1.3-linux-$(uname -m)/install.sh
    ```

  Or download the files yourself from [Releases](https://github.com/seba2390/guitar-leadsheet/releases).

On first launch Leadsheet downloads its models once (about 1.3 GB on disk). Settings lists every part with its source, size and license, and can remove it again.

## From source

```bash
brew install python@3.11 ffmpeg lilypond
python3.11 -m venv .venv
.venv/bin/pip install cython "numpy<2" "setuptools<81" wheel -r requirements.txt
.venv/bin/pip install --no-build-isolation -r requirements-madmom.txt
cd app && cargo run --release
```

The pipeline also runs on its own: `.venv/bin/python -m leadsheet song.mp3 --title "Artist - Song"`. The first run downloads the two models that are not in a package (`python -m leadsheet.weights` does only that). Options: `--no-tab` (a chart of the chords only), `--separation` (`htdemucs`, `htdemucs_6s` with its own guitar stem for band recordings, `htdemucs_ft`, `none`), `--detail` (`triads`, `sevenths`, `full`), `--meter` (`auto`, `auto+odd`, or a fixed `3/4`, `6/8`, ...) and `--device` (`auto`, `cpu`, `mps`, `cuda`). On Linux, the app needs `libasound2-dev`, `libfontconfig-dev`, `libxkbcommon-x11-dev` and `libx11-xcb-dev` to build.

## How it works

[Demucs](https://github.com/adefossez/demucs) isolates the guitar. [madmom](https://github.com/CPJKU/madmom) and [Beat This!](https://github.com/CPJKU/beat_this) track beats and downbeats; madmom and [lv-chordia](https://pypi.org/project/lv-chordia/) give chord evidence, and madmom chroma and key; a [guitar transcription network](https://huggingface.co/xavriley/midi-transcription-models) ([Riley et al., 2024](https://arxiv.org/abs/2402.15258)) hears the notes. A recording that is 20 cents or more off concert pitch is brought into tune first. Leadsheet then:

- decodes chords beat by beat from all of that evidence, with changes cheaper on strong beats, and names each with as much detail as you choose (C, C7, C7(#9));
- picks each voicing from every playable shape on the neck (about 380,000), preferring the exact pitches heard, common fingerings and a hand that stays put;
- finds the key and mode from the chords, cadences and madmom's key network, and the meter from how beats group and split;
- puts every note on a string and fret for the tab.

[LilyPond](https://lilypond.org) engraves the sheet; links are fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp). Results are a starting point: check them by ear. Only use links to recordings you're allowed to download.

## Accuracy

Measured with `bench/` (see its scripts), 0.1.2 against now. The scores of every version, and the larger and more even set of songs that comes next, are in [benchmark/](benchmark/README.md).

- **GuitarSet**, solo acoustic guitar with exact annotations; tuned and trained on players 00–02, scored on players 03–05.
- **68 held-out recordings**, never tuned on, against the most trusted [Ultimate Guitar](https://www.ultimate-guitar.com) chord sheet of each, with the sheet's chords and key moved to sounding pitch. They were scored three times while this version was made: the first two times the chords had got worse, and the fixes (retuning, how much the band counts) were then set on the tuning songs.
- **68 tuning recordings** across 30 genres, scored the same way. They guided the settings for band recordings, so their numbers flatter the engine.

| | 0.1.2 | Now |
|---|---|---|
| GuitarSet: chord root right (share of time) | 78% | 80% |
| GuitarSet: major/minor right | 82% | 84% |
| GuitarSet: sevenths right | 78% | 83% |
| GuitarSet: key right | 80% | 81% |
| GuitarSet: tempo right (within 4%) | 76% | 83% |
| GuitarSet: beats (F) | 0.76 | 0.82 |
| GuitarSet: bar lines (downbeat F) | 0.69 | 0.69 |
| GuitarSet: meter right | 93% | 90% |
| GuitarSet: notes (F) | 0.75 | 0.93 |
| GuitarSet: tab notes on the right string | 90% | 91% |
| GuitarSet: voicing exactly right | 44% | 53% |
| GuitarSet: voicing as held (diagram) right | 49% | 59% |
| Held-out songs: time on chords the sheet uses | 94% | 97% |
| Held-out songs: chord changes the sheet has (F) | 0.60 | 0.72 |
| Held-out songs: sevenths vocabulary (F) | 0.73 | 0.76 |
| Held-out songs: key right | 79% | 77% |
| Held-out songs: meter right | 97% | 95% |
| Held-out songs: tempo right (13 with a tempo on the sheet) | 92% | 100% |
| Tuning songs: time on chords the sheet uses | 91% | 97% |
| Tuning songs: chord changes the sheet has (F) | 0.59 | 0.74 |
| Tuning songs: sevenths vocabulary (F) | 0.72 | 0.75 |
| Tuning songs: key right | 79% | 79% |
| Tuning songs: meter right | 92% | 88% |
| Tuning songs: tempo right (16 with a tempo on the sheet) | 75% | 88% |

What to keep in mind: community sheets are sometimes simplified or wrong, and a few recordings are pitched away from theirs. Beat This! is scored on GuitarSet with weights that never saw it, while the app uses the ones trained on everything. Its training data and lv-chordia's may include some of the well-known songs. Tab on electric guitar (EGDB: 73–76% of notes on the right string in 0.1.2) was not measured again.

Voicings and tablature use **FretNet** (`leadsheet/fretnet.py`), a small network trained for this app on GuitarSet and on synthetic chords cut from it, that hears which fret sounds on each string; it runs in about 10 seconds per song on a laptop CPU. On guitar separated from a band it only chooses among the shapes of the chord already named, as it hears those recordings less well. The tempo comes from the beat tracker and a small fitted chooser that weighs it against half and double tempo (`leadsheet/data/tempo_choice.json`, from `bench/rhythm_lab.py`).

Singer-songwriter and rock guitar does best (chords right about 96% of the time on GuitarSet); jazz and funk comping with rootless voicings is still hard, and 6/8 is often read as 3/4.

## Releasing

Describe the changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md), then, from the branch with them:

```bash
app/script/release.sh 0.1.2
```

It sets the version, dates the changelog section, runs fmt and clippy, opens a pull request into `main` and merges it once CI passes. GitHub then tags the release, builds the macOS and Linux downloads, publishes them with the changelog section as notes and updates the Homebrew cask. When GitHub has no macOS runner free, a job is cancelled without running; the release re-runs such jobs by itself (`release-retry.yml`). The builds start from dependencies compiled on `main` (`release-cache.yml`), so a release takes minutes, not most of an hour. The app offers the new version to everyone at their next launch. `--dry-run` checks everything without changing anything.

## License

MIT. madmom's pretrained models are licensed CC BY-NC-SA 4.0, so their use is non-commercial. Beat This!, lv-chordia and the guitar transcription network are MIT. The recorded guitar notes are CC BY 3.0 and CC BY-SA 3.0; see [their credits](app/assets/sounds/README.md).
