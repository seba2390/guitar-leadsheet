# Developing Leadsheet

`leadsheet/` is the engine (Python), `app/` the desktop app (Rust, GPUI), [benchmark/](benchmark/README.md) the songs it is measured on, [models/](models/README.md) the training of its models and `experiments/` tries that may not last.

## From source

```bash
brew install python@3.11 ffmpeg lilypond
python3.11 -m venv .venv
.venv/bin/pip install cython "numpy<2" "setuptools<81" wheel -r requirements.txt
.venv/bin/pip install --no-build-isolation -r requirements-madmom.txt
cd app && cargo run --release
```

The pipeline also runs on its own: `.venv/bin/python -m leadsheet song.mp3 --title "Artist - Song"`. The first run downloads the models that are not in a package (`python -m leadsheet.weights` does only that). Options: `--no-tab` (a chart of the chords only), `--separation` (`htdemucs`, `htdemucs_6s` with its own guitar stem for band recordings, `htdemucs_ft`, `none`), `--detail` (`triads`, `sevenths`, `full`), `--meter` (`auto`, `auto+odd`, or a fixed `3/4`, `6/8`, ...), `--tuning` (`auto`, `standard` or the strings from the lowest, like `"D A D G B E"`), `--capo` (`auto` or its fret) and `--device` (`auto`, `cpu`, `mps`, `cuda`). On Linux, the app needs `libasound2-dev`, `libfontconfig-dev`, `libxkbcommon-x11-dev` and `libx11-xcb-dev` to build.

## A second listener

With [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-medium) installed, Leadsheet finds many more of the guitar's notes, above all distorted ones. It is optional: its weights are CC BY-NC 4.0 with terms that each user has to accept on Hugging Face, and it needs about 3.3 GB of memory and, on an M1 Pro, about a minute a song. Install the package with `.venv/bin/pip install --no-deps muscriptor` (what else it needs is there already, and a newer NumPy would break madmom), download the model's folder and point `LEADSHEET_MUSCRIPTOR` at it. `--opt second=off` leaves it out.

## How it works

The engine (`leadsheet/`) has a folder for each part of the work, tests included; `engine.py` leads them, `data/` holds the app's own small models:

| Folder | What it does |
|---|---|
| `sound/` | separates the guitar, runs the networks once and keeps what they heard, finds the pitch the song is tuned to |
| `rhythm/` | beats, bars and meter |
| `notes/` | hears the notes and chooses those that belong in the tab |
| `harmony/` | chords, key and spelling |
| `guitar/` | tuning and capo, the string and fret of each note, the shape of each chord |
| `page/` | the sheet, through LilyPond |

A new folder must also be listed for the Linux packages in `app/Cargo.toml` (a test checks it).

[Demucs](https://github.com/adefossez/demucs) isolates the guitar, and its six-stem model tells the guitar's notes from the piano's. With an NVIDIA card, or an Apple chip and 16 GB of memory, [Stem Fission](https://github.com/facebookresearch/stem-fission) v1-Small takes voice, drums and bass out first, and the six-stem model listens again to what is left: only the choice of notes uses that ([why](experiments/fission/README.md); `--opt clean=off` leaves it out). [madmom](https://github.com/CPJKU/madmom) and [Beat This!](https://github.com/CPJKU/beat_this) track beats and downbeats; madmom and [lv-chordia](https://pypi.org/project/lv-chordia/) give chord evidence, and madmom chroma and key; a [guitar transcription network](https://huggingface.co/xavriley/midi-transcription-models) ([Riley et al., 2024](https://arxiv.org/abs/2402.15258)) hears the guitar's notes and [Dettato](https://github.com/kobimusic/dettato) those of the whole band. [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-medium) can listen along (see above). A recording that is 20 cents or more off concert pitch is brought into tune first. Leadsheet then:

- decodes chords beat by beat from all of that evidence, weighed by a small network that learned from tabs, with changes cheaper on strong beats and one decision per chord and song on whether it has a seventh, and names each with as much detail as you choose (C, C7, C7(#9));
- chooses which of all the notes heard belong in the tab: many small decision trees, learned from tabs, weigh how clearly each network hears a note, what sounds with it, where it falls in the beat and how the other verses go;
- finds the tuning and capo from the pitches that keep ringing across the song. Two transcribers listen to both the isolated guitar and a wider mix. When those four views aren't available, or the player sets just the tuning or capo, a finder uses the notes, how well they fit under the hand and whether the lowest ones belong to the guitar or the bass. For tunings with different intervals between strings, the engine searches playable chord shapes directly;
- finds the whole shape held in each chord with a network that read thousands of tabs: from the notes heard, their strings, the same chord elsewhere in the song and the chords around it, weighed against what a second small network thinks of each pitch;
- finds the key and mode from the chords, cadences, phrases and madmom's key network, weighed as learned from songs whose key is known, and the meter from how beats group and split;
- puts every note on a string and fret for the tab, from how the strings sound and where guitarists play such notes (learned from thousands of tabs), and always within reach of one hand. A network listens to each note's overtones, and another reads up to 1,024 notes at a time with what it heard ([models/stringnet](models/stringnet/README.md)).

With `--opt hand_position=on`, an isolated guitar and the string reader, the final TAB also follows the hand forward and backward through nearby attacks.
The isolated guitar's bass register helps locate high accompaniment, and a diagram can suggest a ringing open string.
This happens **after** the diagrams are chosen, so they still use the placements they learned from.
It is off: it gained on the development songs, but the version with it put fewer notes in the right place on the test songs ([measurements](experiments/fission/README.md#the-release-tests-of-2026-12-30)).
The [guitar attribution experiments](experiments/attribution/README.md) replay the current placement order and measure main-guitar and exact TAB precision and recall separately from the benchmark.
The [second listener experiments](experiments/discovery/README.md) compare guitar examples, conditioned separation and direct transcription, then replay their note choices through diagrams and hand tracking.

[LilyPond](https://lilypond.org) engraves the sheet; links are fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp).

Voicings and tablature use **FretNet** (`leadsheet/guitar/fretnet.py`), a small network trained for this app on GuitarSet and on synthetic chords cut from it, that hears which fret sounds on each string; it runs in about 10 seconds per song on a laptop CPU. On guitar separated from a band it only chooses among the shapes of the chord already named, as it hears those recordings less well. The tempo comes from the beat tracker; for a guitar recorded alone a small fitted chooser weighs it against half and double tempo (`leadsheet/data/tempo_choice.json`, trained by [models/tempo](models/tempo/README.md)).

## Releasing

Describe the changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md), then, from the branch with them:

```bash
app/script/release.sh 0.1.2
```

It sets the version, dates the changelog section, runs fmt and clippy, opens a pull request into `main` and merges it once CI passes. GitHub then tags the release, builds the macOS and Linux downloads, publishes them with the changelog section as notes and updates the Homebrew cask. When GitHub has no macOS runner free, a job is cancelled without running; the release re-runs such jobs by itself (`release-retry.yml`). The builds start from dependencies compiled on `main` (`release-cache.yml`), so a release takes minutes, not most of an hour. The app offers the new version to everyone at their next launch. `--dry-run` checks everything without changing anything.

## Licenses of the parts

Leadsheet's own code is MIT. madmom's pretrained models are licensed CC BY-NC-SA 4.0, so their use is non-commercial. Beat This!, lv-chordia, Stem Fission and the guitar transcription network are MIT. Dettato is Apache 2.0. The networks for strings, shapes and tuning learned from the tabs of [SynthTab](https://synthtab.dev), which are CC BY-NC 4.0. MuScriptor, which is not included, is CC BY-NC 4.0. The recorded guitar notes are CC BY 3.0 and CC BY-SA 3.0; see [their credits](app/assets/sounds/README.md).
