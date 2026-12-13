# guitar-leadsheet

Turn a recording of someone singing and playing guitar (an Instagram clip, a
phone video, an MP3, anything ffmpeg can read) into a playable lead sheet:

- **tonality**: tonic and mode (e.g. *G Dorian*, not just "F major")
- **tempo and meter**: BPM and time signature
- **chords with extensions**: Gm7, C9, G7(b13), …
- **voicings**: a chord diagram, notation and tab for every change, using the
  notes that were actually played
- **right-hand pattern**: the most common bass/chord rhythm in a bar
- **outputs**: PDF and MIDI (LilyPond), plus a Markdown summary and full JSON

Everything runs on a laptop CPU. A 73-second clip takes about 1.5 minutes on an
M1 Pro the first time. Re-runs take about 20 seconds because each stage is
cached. No GPU needed.

## Pipeline

| Stage | Tool | Why |
|---|---|---|
| 1. Voice/guitar separation | [Demucs](https://github.com/facebookresearch/demucs) `htdemucs`, two-stem mode | Removes the voice so it doesn't pollute the chord notes. The cheapest Demucs mode. |
| 2. Beats, downbeats, tempo, key, coarse chords | [madmom](https://github.com/CPJKU/madmom) (RNN/DBN beat tracker, CNN key, CNN+CRF chords) | Small, accurate, CPU-only models. Chords are major/minor only and serve as a **root prior**. |
| 3. Note transcription | [Basic Pitch](https://github.com/spotify/basic-pitch) (Spotify), run on the guitar stem | Polyphonic notes with timing and amplitude. Uses CoreML on Mac. |
| 4. Voicing | `leadsheet/voicing.py` | Takes the salient pitches in each chord span and finds the most compact playable fingering in standard tuning (4-fret span, distinct strings). |
| 5. Chord naming | `leadsheet/harmony.py` | Scores the shape's own notes against ~25 chord qualities with the madmom root as a prior, so the name always matches the diagram. |
| 6. Tonality | `harmony.tonality` | madmom's key gives the scale; the chord the music rests on gives the tonic, hence the mode. |
| 7. Bar grid | `__main__.quantize_to_grid` | Snaps chord changes to the bar or half bar, where accompaniment changes almost always fall. |
| 8. Engraving | [LilyPond](https://lilypond.org) | PDF (chord chart, rhythm pattern, staff plus tab) and MIDI. |

## Setup (macOS)

```bash
brew install ffmpeg lilypond
python3.11 -m venv .venv
./.venv/bin/pip install cython "numpy<2" mido "setuptools<81" wheel
./.venv/bin/pip install --no-build-isolation -r requirements.txt
```

## Usage

```bash
mkdir -p input && cp ~/Downloads/some-video.mp4 input/
./.venv/bin/python -m leadsheet input/some-video.mp4 --title "Song title"
open work/some-video/leadsheet.pdf
```

The outputs go to `work/<name>/`: `leadsheet.pdf`, `leadsheet.midi`,
`leadsheet.md`, `analysis.json`, `guitar_notes.mid` (the raw Basic Pitch
transcription), and the separated stems. `input/` and `work/` are gitignored,
so recordings and transcriptions of other people's music never get committed.

`--device mps` or `--device cuda` runs Demucs on a GPU. On a short clip it
barely matters.

## Desktop app

`app/` is a small native UI built on [GPUI](https://gpui.rs) via `gpui-kit`
(the same stack as Pistachio). It runs on macOS, Linux and Windows and has a
light and a dark mode. Drop a song onto the window, or choose a file. You get
the tonality, tempo and meter, the chord diagrams, the right-hand pattern, a
bar-by-bar chart, and a button that opens the PDF.

```bash
cd app
cargo build --profile local
./target/local/leadsheet                    # or: ./target/local/leadsheet song.mp3
script/bundle-macos.sh local && open target/local/Leadsheet.app   # macOS .app
```

The app runs the Python pipeline from this repository's `.venv`. Set
`LEADSHEET_HOME` (repository root) or `LEADSHEET_PYTHON` to run it from
somewhere else.

## How accurate is it? (first test: a 73-second bossa clip of *Mas Que Nada*)

- **Tempo, meter, tonality**: right. 158 BPM in 4/4 (equally 2/2 at 79), G Dorian.
- **Harmonic rhythm and progression**: mostly one chord per bar, and the
  Gm7 – Cm7 – F – Gm7 – C9 loop is musically plausible.
- **Extensions**: plausible but unverified (C9, G7(b13), Dm11). Chords that
  occur only once are marked **(?)** and are often transcription noise.
- **Voicings**: these are *a* correct way to play the detected notes, not
  necessarily his fingering. Audio alone can't tell which string a note was
  played on.

## Ideas for next steps

- **Check voicings against the video**: hand-pose estimation (MediaPipe Hands,
  CPU) on the fretting hand to choose between equivalent fingerings.
- **Melody line**: run Basic Pitch on the vocal stem for a melody staff.
- **Chord smoothing**: an HMM or Viterbi pass over chord candidates, with
  key-aware transition costs, to remove the one-off (?) chords.
- **Larger chord vocabulary**: a large-vocabulary chord model (e.g. BTC) as an
  alternative root/quality prior.
