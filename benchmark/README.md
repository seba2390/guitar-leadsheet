# Benchmark

The songs the engine is measured on, what they are like, and how each version scored.
[OVERVIEW.md](OVERVIEW.md) shows the balance of the songs and the scores over time.

| File | What it is |
|---|---|
| `songs.csv` | One line per song. The only definition of what is in the benchmark. |
| `passes.csv` | What the [checklist](admission/README.md) measured of every song here. A song without a valid pass can't be used. |
| `supplement.csv`, `passages.csv` | Songs with several guitars that teach by the [passages](admission/README.md#songs-with-several-guitars-passages) in which one plays alone, and what was measured of each passage. For training only: never scored, and not in the numbers above. |
| `scores.csv` | What each version scored: date, version, metric, value. |
| `progress.txt` | The train and validation songs that versions are scored on from now on: those that passed the checklist on 2026-12-25. **The scores up to 0.1.7 are the means of 91 other songs, 77 of which failed it, so they don't compare with later ones.** |
| `progress.svg` | The README compares the 0.1.3 control, 0.1.7 **rerun** and latest result on the same 43 songs. The older 91-song timeline stays separate in the overview. Drawn by `python -m benchmark overview`. |
| `OVERVIEW.md` | Tables made from those two. Never edited by hand. |
| `train/`, `validation/`, `test/` | `data_statistics.md`: how genres, time signatures, keys, tempos, tunings, capos and decades are spread in that split. Never edited by hand. |
| `learned.json` | Which songs, and which guitars of `supplement.csv`, each of the app's models learned from. All of them passed the checklist. Up to 0.1.7 the models also learned from songs that didn't. Written by [models/](../models/README.md). |
| `results/` | What each version got on the songs here, the test songs too, one file per version. Songs that didn't pass the checklist are left out. |
| `data/` | Each song's `<id>.gp` or `.gpx`, `<id>.json` and audio. Local only, never committed. |
| `data/youtube.csv` | Where each song's recording is. `confirmed`: it fits the tab. `none`: nothing tried does. Anything else: picked by name and length only. Local only. |

```bash
python -m benchmark             # check both files and print the balance
python -m benchmark overview    # rewrite OVERVIEW.md and the data_statistics.md of each split
python -m benchmark missing     # songs whose files aren't in data/ yet
python -m benchmark import DIR  # take in the .gp, .gpx and .json files of a folder and the folders in it
python -m benchmark admit       # run the checklist on every song whose files or rules changed
python -m benchmark prune       # take the songs that fail it off the list
python -m benchmark audio       # check supplied recordings locally first, then find missing recordings
python -m benchmark fetch       # get the recordings already found, on another machine
python -m benchmark.run         # run the engine on the train and validation songs and score it
benchmark/spark.sh HOST --jobs 14 --tag NAME   # the same on a DGX Spark
python -m benchmark.run --set test             # the test songs: for a release only
python -m unittest discover -s benchmark/tests -t .
```

The maintainer hands over new songs once in a while. Each first gets its row in `songs.csv` (id, artist, title, genre, year, split,
and anything allowed for the rest). `import` then copies each file to `data/` and writes what the tab says in that row. It
finds the song by `source_url` in the `.json`, so file names don't matter; `X.gp` goes with
`X.gp.meta.json`, `X.gp.json` or `X.json`. A song from elsewhere has its `id` in the `.json`.
Tabs of Guitar Pro 3 to 5 (`.gp3`, `.gp4`, `.gp5`) work too, with `pip install PyGuitarPro`. The originals stay where they are. It prints what
changed, marks with `!` where the two files disagree, and skips what it can't read.

**Every song must pass the [checklist](admission/README.md)** before anything may learn from it or be scored on it.

`tabs.py` reads a tab: bars, chords and notes in playing order (repeats, endings and codas followed),
in seconds of the tab's own tempo. A marked pickup lasts as long as its longest voice,
without changing the time signature. Chords are what sounds, also with a capo.

`align.py` finds where each moment of the tab is in the recording, by comparing the pitches (needs
librosa). `Fit.sure` says whether it is the right recording. It would rather doubt a right one than
accept a wrong one, such as a live version; a song without it must not be scored. On the first 195
songs with a tab, 190 recordings fit, most by a wide margin.

`recordings.py` tries up to six videos per song and keeps the first that fits. It passes over live and
alternate versions unless the tab is of one, and stops when YouTube asks whether we are a person.
A song whose recording isn't `confirmed` must not be scored. Some tabs, mostly of traditional songs,
are arrangements that follow no recording.

`score.py` compares a lead sheet with the tab. Chords count by time, among the tab's own chord names.
Beats and bar lines may be 0.1 seconds off, notes too. The lead sheet has one guitar and the tab every
player, so a note is right when anyone but the singer plays it, and found is counted against the main guitar.

The tuning is right when all six open strings are, as they sound: a recording can't tell a guitar tuned down
with a capo from one that isn't. `string` and `voicing` are of the songs in standard tuning without a capo, as
they always were; `fret` and `shape` are the same of every six-string guitar. `--opt tuning=tab` tells the engine
the tab's tuning, which shows what not knowing it costs.

## Train, validation and test

| Split | What it is for | Which models score it |
|---|---|---|
| `train` | The models learn from these songs, and these are the ones to study one by one. | Five-fold ones that never saw the artist. |
| `validation` | To choose between versions, settings and models. No model learns from them. | The app's own, see below. |
| `test` | To say how good a release is. Scored for a release only, never to choose anything. | The app's own, see below. |

An artist is in one split only. The test songs
were picked first, by song. Validation is a fifth of what was not test, picked on 2026-12-24 to be like the rest in
genre, time signature, tuning, capo and mode, without looking at scores.

An artist of a validation or test song may teach by [passages](admission/README.md#songs-with-several-guitars-passages) of another song.
`benchmark.run` then scores that validation or test song as it does the train songs: for each model the artist taught, with the five-fold
one that never heard them. `learned.json` says which model learned from what.

The models up to 0.1.7 are older than this split or the checklist: they learned from songs that failed it, and up to 0.1.6 from the
validation songs too. Those in `learned.json` now learned only from the train songs and the passages, besides data that isn't songs.

## Columns of songs.csv

| Column | Meaning |
|---|---|
| `id` | `artist-title`, as in the tab's link. Names the files in `data/`. Never changes. |
| `artist`, `title` | For people to read. |
| `genre` | One of twelve; the names are in `catalog.py`. |
| `year` | First release of this recording, from memory: the files don't have it. Empty: not known. |
| `meter` | `4/4`, `3/4`, `6/8`, ..., or `mixed` when no kind of meter has 85% of the song. |
| `key` | As it sounds, not as fingered with a capo. |
| `bpm` | Of the beat that is felt: the dotted quarter in 6/8 and 12/8. |
| `tuning`, `capo` | Of the main guitar. |
| `split` | `train`, `validation` or `test`, see above. |
| `traits` | `file`: meter to capo are read from the song's tab. `estimate`: the row is new and its tab not taken in yet; it can't be scored or committed. |
| `unscored` | `key`, `chords` or both: the song's own files don't settle it, so it isn't scored. |
| `part` | `tuned`: picked because their tuning is rare, so they say nothing about how common a tuning is. `even` and `extra` come from an older plan and mean the same; use `even`. |

## Rules

- **Test songs never guide anything.** They are scored for a release, not while trying things out.
  Every time they are scored counts, and is mentioned with the result.
- **Every song has passed the [checklist](admission/README.md).** The code refuses any other. No exceptions by hand.
- **Models learn from train songs and admitted passages only**, and validation chooses between them.
- **A song keeps its split.** A new song goes where its artist's train or validation songs are. Of new artists half go to
  test, and of the rest a fifth to validation, drawn without looking at how the engine does on them.
  A song that failed the checklist is in no split: its passages may teach whatever it was drawn for.
- **Every version is scored on the songs of `progress.txt`** for the timeline: `python -m benchmark.run --tag NAME`, then
  `--tag NAME --record VERSION` and `python -m benchmark overview`. That list doesn't change when songs are added.
  `0.1.7-rerun` is the historical fit scored again with the new checklist, not a clean training run.
  `0.1.3-control` uses the tagged engine with its song-trained tempo chooser off ([replay](../experiments/neck/replay.py)).
  For a preview on main use `--record VERSION-candidate` with the completed train and validation run.
  Recording `VERSION` replaces its preview in the timeline; remove the superseded
  `results/VERSION-candidate.json` when committing the release scores. Never use a test run for the preview.
- **Other sets aren't compared with each other.** When songs are added or removed, score the previous
  version again on the new list before comparing two versions on it.
- Recordings, tabs and links never go into the repository.

Versions up to 0.1.3 were also measured on other songs and on GuitarSet. That is gone since 2026-12-23, as the
scores can't be compared; it is in git's history.
