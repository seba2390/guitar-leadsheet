# Models

Everything that is learned: each folder here makes one of the app's models and tests it. The code that **runs** a model is in
[`leadsheet/`](../leadsheet), as it ships with the app, and the finished weights are in `leadsheet/data/`.

| | What it decides | Runs in | Weights |
|---|---|---|---|
| [`notes/`](notes/README.md) | which of the notes heard belong in the tab | `leadsheet/notes/notechooser.py` | `notes.npz` |
| [`chords/`](chords/README.md) | the name of each chord | `leadsheet/harmony/chordnamer.py` | `chords.npz` |
| [`key/`](key/README.md) | the key | `leadsheet/harmony/keyfinder.py` | `key.json` |
| [`tuning/`](tuning/README.md) | the guitar's tuning and capo | `leadsheet/guitar/tuningfinder.py` | `tuning.npz` |
| [`fingering/`](fingering/README.md) | the string of each note, from the notes alone | `leadsheet/guitar/fingering.py` | `fingering.pt` |
| [`shapes/`](shapes/README.md) | the shapes guitarists hold | `leadsheet/guitar/shapenet.py` | `shapes.pt` |
| [`voicing/`](voicing/README.md) | which of those is held in each chord | `leadsheet/guitar/voicing.py` | `voicing.pt` |
| [`stringnet/`](stringnet/README.md) | the string of each note, **by listening** | `leadsheet/guitar/stringnet.py`, `reader.py` | `stringnet.pt` |
| [`tuningnet/`](tuningnet/README.md) | the tuning and capo, **by listening**, together with `tuning/` | `leadsheet/guitar/tuningnet.py` | `tuningnet.pt` |
| [`tempo/`](tempo/README.md) | the tempo of a guitar recorded alone: the beat tracker's, half or double | `leadsheet/rhythm/meter.py` | `tempo_choice.json` |

`common/synthtab.py` reads the 20,000 tabs of [SynthTab](https://synthtab.dev) (CC BY-NC 4.0; `python -m models.common.synthtab all_jams.zip`), without the
songs on our list. `common/folds.py` parts the artists in five.

## Training

They learn from the train songs of the [benchmark](../benchmark/README.md), never from validation or test songs, and some first from
SynthTab. All but the key, the shapes and the tempo also learn from [passages of songs with several guitars](../benchmark/admission/README.md#songs-with-several-guitars-passages); run
`python -m benchmark.run --passages` first. Each learns from what the ones before it make of the songs, so the order is

```bash
python -m models.notes.train
python -m models.chords.train
python -m models.key.train
python -m models.tuning.train        # --net: first its network anew, from SynthTab
python -m models.fingering.train
python -m models.shapes.train
python -m models.voicing.train
python -m models.tempo.train GUITARSET   # needs none of the others, so at any point
# models.tuningnet, then models.stringnet, whose reader learns from what the app finds with it: see their READMEs
```

Without `--save` each makes five models, each without a fifth of the artists, and those score the train songs, and
validation and test songs whose artist taught by passages: nothing is scored with a model that saw the artist.
`models.shapes` learns from SynthTab only and so needs one model; so does the network of `models.tuning`, of which our
songs only teach how much it, the lowest notes and the sort of song count. `models.tempo` only prints how often it is
right, by player and artist; no score of the benchmark depends on it. `--save` learns from all train songs and
passages it may use, writes the app's model and puts the songs in `benchmark/learned.json`: commit both together.
For stacked models, use the same held-out artist fold for the entire upstream pipeline, including the
predictions used as training inputs. The app fit combines out-of-fold examples. Shared SynthTab practice
simulates note confidence rather than sampling it from benchmark songs. The [clean run](../experiments/clean/README.md)
records the exact inputs and commands.
The tuning listener's ear learns from the same checked real clips as the string listeners, including passages.
Only whole train songs provide the tuning judge's real song examples.

## A new model

It gets a folder here with a README and its tests, and when it takes many tries, a log of its runs and what was decided: `stringnet/`
shows how. Tries that may not last belong in `experiments/`.
