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

Leadsheet finds the key and mode, tempo, meter (including 6/8, swing and shuffle), chords with voicings, the strumming pattern and a tab of every note, and engraves them into a PDF. Drop an audio or video file, or paste a YouTube or Instagram link; only the sound is used. Everything runs on your computer.

## Install

- **macOS:**

  ```bash
  brew install --cask seba2390/tap/leadsheet
  ```

- **Linux (x86_64 and ARM64):** paste the command for your system into a terminal. It picks the
  right download for your processor.
  - Debian, Ubuntu 24.04 or newer:

    ```bash
    curl -fLO https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.2/leadsheet_0.1.2-1_$(dpkg --print-architecture).deb && sudo apt install ./leadsheet_0.1.2-1_$(dpkg --print-architecture).deb
    ```

  - Fedora and other RPM-based systems:

    ```bash
    sudo dnf install https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.2/leadsheet-0.1.2-1.$(uname -m).rpm
    ```

  - Any other distribution (installs for your user only, no root, and adds "Leadsheet" to your
    app launcher; you need Python 3.10–3.12 with venv and headers, ffmpeg, LilyPond 2.24+, git
    and a C compiler):

    ```bash
    curl -fL https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.2/leadsheet-v0.1.2-linux-$(uname -m).tar.gz | tar xz && leadsheet-v0.1.2-linux-$(uname -m)/install.sh
    ```

  Or download the files yourself from [Releases](https://github.com/seba2390/guitar-leadsheet/releases).

On first launch Leadsheet downloads its models once (about 1.3 GB on disk). Settings lists every part with its source, size and license, and can remove it again.

## From source

```bash
brew install python@3.11 ffmpeg lilypond
python3.11 -m venv .venv
.venv/bin/pip install cython "numpy<2" "setuptools<81" wheel -r requirements.txt
.venv/bin/pip install --no-deps -r requirements-basic-pitch.txt
.venv/bin/pip install --no-build-isolation -r requirements-madmom.txt
cd app && cargo run --release
```

The pipeline also runs on its own: `.venv/bin/python -m leadsheet song.mp3 --tab`. Options: `--separation` (`htdemucs`, `htdemucs_6s` with its own guitar stem for band recordings, `htdemucs_ft`, `none`), `--detail` (`triads`, `sevenths`, `full`), `--meter` (`auto`, `auto+odd`, or a fixed `3/4`, `6/8`, ...) and `--device` (`auto`, `cpu`, `mps`, `cuda`). On Linux, the app needs `libfontconfig-dev`, `libxkbcommon-x11-dev` and `libx11-xcb-dev` to build.

## How it works

[Demucs](https://github.com/adefossez/demucs) isolates the guitar. [madmom](https://github.com/CPJKU/madmom) tracks beats and downbeats and gives chord, chroma and key evidence; [Basic Pitch](https://github.com/spotify/basic-pitch) transcribes the notes. Leadsheet then:

- decodes chords beat by beat from all three kinds of evidence, with changes cheaper on strong beats, and names each with as much detail as you choose (C, C7, C7(#9));
- picks each voicing from every playable shape on the neck (about 380,000), preferring the exact pitches heard, common fingerings and a hand that stays put;
- finds the key and mode from the chords, cadences and madmom's key network, and the meter from how beats group and split;
- puts every note on a string and fret for the tab.

[LilyPond](https://lilypond.org) engraves the sheet; links are fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp). Results are a starting point: check them by ear. Only use links to recordings you're allowed to download.

## Accuracy

Measured with `bench/` (see its scripts) on three references. GuitarSet's held-out players and EGDB were never tuned or trained on; the songs guided a few settings for band recordings (how much the chord network counts, how costly a chord change is, and the tempo chooser, checked leave-one-out), so their numbers flatter the engine a little:

- **GuitarSet**, solo acoustic guitar with exact annotations; tuned and trained on players 00–02, scored on players 03–05.
- **EGDB**, electric guitar played through several amps, labelled string by string; only scored, never trained or tuned on.
- **68 well-known recordings** across 30 genres (pop, rock, folk, soul, country, reggae, blues, jazz, bossa nova, Latin, chanson, metal, open tunings), scored against the most trusted [Ultimate Guitar](https://www.ultimate-guitar.com) chord sheet of each (rated 4.5+ by at least 100 people), with the sheet's chords and key moved to sounding pitch (capo, lowered tuning). Community sheets are sometimes simplified or wrong; 7 recordings are pitched away from their sheet (tuned down, live in another key) and are scored in the sheet's key.

| | 0.1.0 | Now |
|---|---|---|
| GuitarSet held-out: chord root right (share of time) | 72% | 78% |
| GuitarSet held-out: major/minor right | 75% | 82% |
| GuitarSet held-out: sevenths right | 70% | 78% |
| GuitarSet held-out: key right | 50% | 80% |
| GuitarSet held-out: tempo right (within 4%) | 68% | 76% |
| GuitarSet held-out: bar lines (downbeat F) | 0.63 | 0.69 |
| GuitarSet held-out: voicing exactly right | 23% | 44% |
| GuitarSet held-out: voicing as held (diagram) right | 31% | 49% |
| GuitarSet held-out: voicing has the right notes | 30% | 46% |
| GuitarSet held-out: chord-shape strings right | 61% | 80% |
| GuitarSet held-out: notes heard that were played (precision) | 65% | 73% |
| GuitarSet held-out: tab notes on the right string | no tab | 90% |
| EGDB (electric): tab notes on the right string | no tab | 73–76% |
| Songs: time on chords the sheet uses | 83% | 90% |
| Songs: chord changes the sheet has (F) | 0.38 | 0.58 |
| Songs: sevenths vocabulary (F) | 0.60 | 0.72 |
| Songs: key right | 45% | 79% |
| Songs: meter right | 88% | 92% |
| Songs: tempo right (16 with a tempo on the sheet) | 69% | 75% |

Voicings and tablature use **FretNet** (`leadsheet/fretnet.py`), a small network trained for this app on GuitarSet and on synthetic chords cut from it, that hears which fret sounds on each string; it runs in about 10 seconds per song on a laptop CPU. On guitar separated from a band it only chooses among the shapes of the chord already named, as it hears those recordings less well. The tempo comes from madmom's beat tracker and a small fitted chooser that weighs it against half and double tempo (`leadsheet/data/tempo_choice.json`, from `bench/rhythm_lab.py`).

Singer-songwriter and rock guitar does best (chords right about 96% of the time on GuitarSet); jazz and funk comping with rootless voicings is still hard, and 6/8 is often read as 3/4.

## Releasing

Describe the changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md), then, from the branch with them:

```bash
app/script/release.sh 0.1.2
```

It sets the version, dates the changelog section, runs fmt and clippy, opens a pull request into `main` and merges it once CI passes. GitHub then tags the release, builds the macOS and Linux downloads, publishes them with the changelog section as notes and updates the Homebrew cask. When GitHub has no macOS runner free, a job is cancelled without running; the release re-runs such jobs by itself (`release-retry.yml`). The builds start from dependencies compiled on `main` (`release-cache.yml`), so a release takes minutes, not most of an hour. The app offers the new version to everyone at their next launch. `--dry-run` checks everything without changing anything.

## License

MIT. madmom's pretrained models are licensed CC BY-NC-SA 4.0, so their use is non-commercial.
