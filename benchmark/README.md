# Benchmark

The songs the engine is measured on, what they are like, and how each version scored.
[OVERVIEW.md](OVERVIEW.md) shows the balance of the songs and the scores over time.

| File | What it is |
|---|---|
| `songs.csv` | One line per song. The only definition of what is in the benchmark. |
| `scores.csv` | What each version scored: date, version, metric, value. |
| `progress.txt` | The 91 train and validation songs those scores are the means of. Always the same, so that versions compare. |
| `progress.svg` | The chart of those scores in the main README. Drawn by `python -m benchmark overview`. |
| `OVERVIEW.md` | Tables made from those two. Never edited by hand. |
| `train/`, `validation/`, `test/` | `data_statistics.md`: how genres, time signatures, keys, tempos, tunings, capos and decades are spread in that split. Never edited by hand. |
| `learned.json` | Which songs each of the app's models learned from. Written by `train_*.py --save`. |
| `results/` | What each version got on every song, the test songs too, one file per version. |
| `stringnet/` | The network that hears which string a note is on: code, training runs, decisions. Not in the engine yet. |
| `lab/` | Experiments, with what they gave. |
| `data/` | Each song's `<id>.gp` or `.gpx`, `<id>.json` and audio. Local only, never committed. |
| `links.txt` | Where each song's tab is, in the best order to collect them: wherever one stops, the songs so far are about as even as they can be. Local only. |
| `data/youtube.csv` | Where each song's recording is. `confirmed`: it fits the tab. `none`: nothing tried does. Anything else: picked by name and length only. Local only. |

```bash
python -m benchmark             # check both files and print the balance
python -m benchmark overview    # rewrite OVERVIEW.md and the data_statistics.md of each split
python -m benchmark missing     # songs whose files aren't in data/ yet
python -m benchmark import DIR  # take in the .gp, .gpx and .json files of a folder and the folders in it
python -m benchmark audio       # find, check and keep the recording of each of them
python -m benchmark fetch       # get the recordings already found, on another machine
python -m benchmark.run         # run the engine on the train and validation songs and score it
benchmark/spark.sh HOST --jobs 14 --tag NAME   # the same on a DGX Spark
python -m benchmark.run --set test             # the test songs: for a release only
python -m unittest benchmark.test_benchmark benchmark.test_tabs benchmark.test_align benchmark.test_score benchmark.test_stringnet
```

`import` copies each file to `data/` and replaces the song's estimates with what the tab says. It
finds the song by `source_url` in the `.json`, so file names don't matter; `X.gp` goes with
`X.gp.meta.json`, `X.gp.json` or `X.json`. A song from elsewhere is already on the list and has its `id` in the `.json`.
Tabs of Guitar Pro 3 to 5 (`.gp3`, `.gp4`, `.gp5`) work too, with `pip install PyGuitarPro`. The originals stay where they are. It prints what
changed, marks with `!` where the two files disagree, and skips what it can't read.

**A song needs a guitar part.** `import` looks for a guitar with six strings or more that plays in at least 5% of the
bars. Without one there is nothing to compare a guitar lead sheet with: tabs of such songs come with a track
"@$Chords$@" that nobody plays, and up to 0.1.3 they were scored against that. Such a song is taken off `songs.csv` and
`links.txt`, and what `data/` has of it goes to `data/no-guitar/`. Of the first 259 songs with a tab 17 left that way.
The other songs on the list have no tab here yet, so nobody has checked them.

`tabs.py` reads a tab: bars, chords and notes in playing order (repeats, endings and codas followed),
in seconds of the tab's own tempo. Chords are what sounds, also with a capo.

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
| `validation` | To choose between versions, settings and models. No model learns from them. | The app's own. |
| `test` | To say how good a release is. Scored for a release only, never to choose anything. | The app's own. |

An artist is never in both train and validation. Many artists of test songs also have songs in train, as the test songs
were picked first, by song. Validation is a fifth of what was not test, picked on 2026-12-24 to be like the rest in
genre, time signature, tuning, capo and mode, without looking at scores.

**The models in the app are older than this split** (0.1.6 and before): they learned from the validation songs too.
`learned.json` says which model learned from what, and until a model is in it `benchmark.run` scores the validation
songs with its five-fold ones, as it does the train songs.

## Training

`train_*.py` make the small models in `leadsheet/data/` from the train songs, and some first from the 20,000 tabs
of [SynthTab](https://synthtab.dev) (CC BY-NC 4.0; `python -m benchmark.synthtab all_jams.zip` reads them, without
the songs on our list). Each learns from what the ones before it make of the songs, so the order is: `train_notes`,
`train_chords`, `train_key`, `train_tuning`, `train_fingering`, `train_shapes`, `train_voicing`. Without `--save` they
make five models, each without a fifth of the artists, and those score the train songs: nothing is scored with a
model that saw the artist. `train_shapes` has only SynthTab to learn from and so needs one model. So does the network of `train_tuning`, which is
only made anew with `--net`; what our songs teach is how much it, the lowest notes and the sort of song count.
`--save` learns from all train songs, writes the app's model and puts the songs in `learned.json`: commit both together.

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
| `traits` | `estimate`: meter to capo were filled in from memory or from Wikipedia. `file`: read from the song's `.gp`. |
| `unscored` | `key`, `chords` or both: the song's own files don't settle it, so it isn't scored. |
| `part` | `even`: one of the 1,200 picked to spread every trait. `extra`: the rest, mostly 4/4 in standard tuning, there mainly to learn from. `tuned`: picked because their tuning is rare, so they say nothing about how common a tuning is. |

**Estimates only serve to balance the list.** Nothing may be scored against a song whose traits
are still `estimate`; its own files replace them first.

## Rules

- **Test songs never guide anything.** They are scored for a release, not while trying things out.
  Every time they are scored counts, and is mentioned with the result.
- **Every song has a guitar part**, which `import` checks. No exceptions by hand.
- **Models learn from train songs only**, and validation chooses between them.
- **A song keeps its split.** A new song goes where its artist's train or validation songs are. Of new artists, half of
  the even songs go to test, equally within each genre and time signature; of the rest a fifth goes to validation.
- **Every version is scored on the songs of `progress.txt`** for the timeline: `python -m benchmark.run --tag NAME`, then
  `--tag NAME --record VERSION` and `python -m benchmark overview`. That list doesn't change when songs are added.
- **Other sets aren't compared with each other.** When songs are added or removed, score the previous
  version again on the new list before comparing two versions on it.
- **The two parts are scored apart**, so that the many extra 4/4 songs don't hide how the rarer kinds do.
- **Balance** of the even part: genres equal; more 3/4, 6/8 and odd meters than in real life, because that is where
  the engine fails; every key, tempo range and common tuning present.
- Recordings, tabs and links never go into the repository.

Versions up to 0.1.3 were also measured on other songs and on GuitarSet. That is gone since 2026-12-23, as the
scores can't be compared; it is in git's history.
