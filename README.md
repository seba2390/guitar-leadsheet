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
    curl -fLO https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.7/leadsheet_0.1.7-1_$(dpkg --print-architecture).deb && sudo apt install ./leadsheet_0.1.7-1_$(dpkg --print-architecture).deb
    ```

  - Fedora and other RPM-based systems:

    ```bash
    sudo dnf install https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.7/leadsheet-0.1.7-1.$(uname -m).rpm
    ```

  - Any other distribution (installs for your user only, no root, and adds "Leadsheet" to your
    app launcher; you need Python 3.10–3.12 with venv and headers, ffmpeg, LilyPond 2.24+, git
    and a C compiler):

    ```bash
    curl -fL https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.7/leadsheet-v0.1.7-linux-$(uname -m).tar.gz | tar xz && leadsheet-v0.1.7-linux-$(uname -m)/install.sh
    ```

  Or download the files yourself from [Releases](https://github.com/seba2390/guitar-leadsheet/releases).

On first launch Leadsheet downloads its models once (about 1.6 GB on disk). Settings lists every part with its source, size and license, and can remove it again.

## From source

```bash
brew install python@3.11 ffmpeg lilypond
python3.11 -m venv .venv
.venv/bin/pip install cython "numpy<2" "setuptools<81" wheel -r requirements.txt
.venv/bin/pip install --no-build-isolation -r requirements-madmom.txt
cd app && cargo run --release
```

The pipeline also runs on its own: `.venv/bin/python -m leadsheet song.mp3 --title "Artist - Song"`. The first run downloads the three models that are not in a package (`python -m leadsheet.weights` does only that). Options: `--no-tab` (a chart of the chords only), `--separation` (`htdemucs`, `htdemucs_6s` with its own guitar stem for band recordings, `htdemucs_ft`, `none`), `--detail` (`triads`, `sevenths`, `full`), `--meter` (`auto`, `auto+odd`, or a fixed `3/4`, `6/8`, ...), `--tuning` (`auto`, `standard` or the strings from the lowest, like `"D A D G B E"`), `--capo` (`auto` or its fret) and `--device` (`auto`, `cpu`, `mps`, `cuda`). On Linux, the app needs `libasound2-dev`, `libfontconfig-dev`, `libxkbcommon-x11-dev` and `libx11-xcb-dev` to build.

### A second listener

With [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-medium) installed, Leadsheet finds many more of the guitar's notes, above all distorted ones. It is optional: its weights are CC BY-NC 4.0 with terms that each user has to accept on Hugging Face, and it needs about 3.3 GB of memory and, on an M1 Pro, about a minute a song. Install the package with `.venv/bin/pip install --no-deps muscriptor` (what else it needs is there already, and a newer NumPy would break madmom), download the model's folder and point `LEADSHEET_MUSCRIPTOR` at it. `--opt second=off` leaves it out.

## How it works

[Demucs](https://github.com/adefossez/demucs) isolates the guitar, and its six-stem model tells the guitar's notes from the piano's. [madmom](https://github.com/CPJKU/madmom) and [Beat This!](https://github.com/CPJKU/beat_this) track beats and downbeats; madmom and [lv-chordia](https://pypi.org/project/lv-chordia/) give chord evidence, and madmom chroma and key; a [guitar transcription network](https://huggingface.co/xavriley/midi-transcription-models) ([Riley et al., 2024](https://arxiv.org/abs/2402.15258)) hears the guitar's notes and [Dettato](https://github.com/kobimusic/dettato) those of the whole band. [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-medium) can listen along (see below). A recording that is 20 cents or more off concert pitch is brought into tune first. Leadsheet then:

- decodes chords beat by beat from all of that evidence, weighed by a small network that learned from tabs, with changes cheaper on strong beats and one decision per chord and song on whether it has a seventh, and names each with as much detail as you choose (C, C7, C7(#9));
- chooses which of all the notes heard belong in the tab: many small decision trees, learned from tabs, weigh how clearly each network hears a note, what sounds with it, where it falls in the beat and how the other verses go;
- finds the guitar's tuning and capo with a network that learned from thousands of tabs which notes lie well under the hand in each tuning, and from the lowest notes: nothing sounds below the lowest string, so a low D that is the guitar's and not the bass's means a string is tuned down (a song often doesn't give it away, so what is usual counts too, and you can set it yourself). Strings, frets and shapes are then chosen as that guitar has them;
- finds the whole shape held in each chord with a network that read thousands of tabs: from the notes heard, their strings, the same chord elsewhere in the song and the chords around it, weighed against what a second small network thinks of each pitch;
- finds the key and mode from the chords, cadences, phrases and madmom's key network, weighed as learned from songs whose key is known, and the meter from how beats group and split;
- puts every note on a string and fret for the tab, from how the strings sound and where guitarists play such notes (learned from thousands of tabs), and always within reach of one hand.

[LilyPond](https://lilypond.org) engraves the sheet; links are fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp). Results are a starting point: check them by ear. Only use links to recordings you're allowed to download.

## Accuracy

Measured on whole songs, against a full tab of each lined up with its recording. The songs are split into train, validation and test; the test songs never guide the engine. The songs, the rules and the scores of every version are in [benchmark/](benchmark/README.md); more songs are being added.

| | 128 test songs: 0.1.6 | 0.1.7 | 127 train and validation songs: 0.1.6 | 0.1.7 |
|---|---|---|---|---|
| Chord root right (share of time) | 85% | 85% | 84% | 84% |
| Major/minor right | 81% | 81% | 83% | 83% |
| Sevenths right | 74% | 74% | 71% | 71% |
| Key right | 80% | 80% | 80% | 80% |
| Time signature right | 87% | 87% | 91% | 91% |
| Tempo right (within 4%) | 77% | 77% | 82% | 82% |
| Beats (F, within 0.1 s) | 84% | 84% | 84% | 84% |
| Bar lines (F, within 0.1 s) | 77% | 77% | 77% | 77% |
| Guitar notes (F, within 0.1 s) | 65% | 66% | 64% | 66% |
| Notes on the right string (standard tuning) | 68% | 68% | 65% | 66% |
| Notes on the right string and fret (any tuning) | 51% | 56% | 44% | 52% |
| Chord shape exactly right (any tuning) | 9% | 14% | 12% | 14% |
| Tuning right | 65% | 69% | 51% | 65% |
| Capo right | 85% | 87% | 79% | 85% |

The test songs were scored once for this release. The others were used to choose between methods, so they flatter 0.1.7 a little. No song was scored with a model that had learned from it.

Most songs have a whole band, and telling the guitar's notes from the other players' is the hardest part. The tuning is the other one: more than half the capos and drop tunings, and nearly all open tunings, are still missed, and with the wrong tuning few frets can be right, so set it yourself when you know it. Songs in odd or changing time do worse in everything, and slow songs are sometimes read at double speed.

Voicings and tablature use **FretNet** (`leadsheet/fretnet.py`), a small network trained for this app on GuitarSet and on synthetic chords cut from it, that hears which fret sounds on each string; it runs in about 10 seconds per song on a laptop CPU. On guitar separated from a band it only chooses among the shapes of the chord already named, as it hears those recordings less well. The tempo comes from the beat tracker; for a guitar recorded alone a small fitted chooser weighs it against half and double tempo (`leadsheet/data/tempo_choice.json`).

## Releasing

Describe the changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md), then, from the branch with them:

```bash
app/script/release.sh 0.1.2
```

It sets the version, dates the changelog section, runs fmt and clippy, opens a pull request into `main` and merges it once CI passes. GitHub then tags the release, builds the macOS and Linux downloads, publishes them with the changelog section as notes and updates the Homebrew cask. When GitHub has no macOS runner free, a job is cancelled without running; the release re-runs such jobs by itself (`release-retry.yml`). The builds start from dependencies compiled on `main` (`release-cache.yml`), so a release takes minutes, not most of an hour. The app offers the new version to everyone at their next launch. `--dry-run` checks everything without changing anything.

## License

MIT. madmom's pretrained models are licensed CC BY-NC-SA 4.0, so their use is non-commercial. Beat This!, lv-chordia and the guitar transcription network are MIT. Dettato is Apache 2.0. The networks for strings, shapes and tuning learned from the tabs of [SynthTab](https://synthtab.dev), which are CC BY-NC 4.0. MuScriptor, which is not included, is CC BY-NC 4.0. The recorded guitar notes are CC BY 3.0 and CC BY-SA 3.0; see [their credits](app/assets/sounds/README.md).
