# Benchmark

The songs the engine is measured on, what they are like, and how each version scored.
[OVERVIEW.md](OVERVIEW.md) shows the balance of the songs and the scores over time.

| File | What it is |
|---|---|
| `songs.csv` | One line per song. The only definition of what is in the benchmark. |
| `scores.csv` | One line per score of a version: date, version, set, metric, value. Lines are only added. |
| `OVERVIEW.md` | Tables made from those two. Never edited by hand. |
| `data/` | Each song's `<id>.gp`, `<id>.json` and audio. Local only, never committed. |
| `links.txt` | Where each song's tab is, in the best order to collect them: wherever one stops, the songs so far are about as even as they can be. Local only. |
| `data/youtube.csv` | Where each song's recording is. `confirmed`: it fits the tab. `none`: nothing tried does. Anything else: picked by name and length only. Local only. |

```bash
python -m benchmark             # check both files and print the balance
python -m benchmark overview    # rewrite OVERVIEW.md
python -m benchmark missing     # songs whose files aren't in data/ yet
python -m benchmark import DIR  # take in the .gp and .json files of a folder
python -m benchmark audio       # find, check and keep the recording of each of them
python -m unittest benchmark.test_benchmark benchmark.test_tabs benchmark.test_align
```

`import` copies each file to `data/` and replaces the song's estimates with what the tab says. It
finds the song by `source_url` in the `.json`, so file names don't matter; `X.gp` goes with
`X.gp.meta.json`, `X.gp.json` or `X.json`. The originals stay where they are. It prints what
changed, marks with `!` where the two files disagree, and skips what it can't read.

`tabs.py` reads a tab: bars, chords and notes in playing order (repeats, endings and codas followed),
in seconds of the tab's own tempo. Chords are what sounds, also with a capo.

`align.py` finds where each moment of the tab is in the recording, by comparing the pitches (needs
librosa). `Fit.sure` says whether it is the right recording. It would rather doubt a right one than
accept a wrong one, such as a live version; a song without it must not be scored. It was tried on
39 songs with chords only, and on few real tabs so far.

`recordings.py` tries up to six videos per song, likeliest first, and keeps the first that fits.
A song whose recording isn't `confirmed` must not be scored. Some tabs, mostly of traditional songs,
are arrangements that follow no recording.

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
| `split` | `tuning` or `heldout`, see below. |
| `traits` | `estimate`: meter to capo were filled in from memory or from Wikipedia. `file`: read from the song's `.gp`. |
| `part` | `even`: one of the 1,200 picked to spread every trait. `extra`: the rest, mostly 4/4 in standard tuning, there mainly to learn from. |

**Estimates only serve to balance the list.** Nothing may be scored against a song whose traits
are still `estimate`; its own files replace them first.

## Rules

- **Held-out songs are never tuned on.** They are scored for a release, not while trying things out.
  Every time they are scored counts, and is mentioned with the result.
- **A song keeps its split.** New even songs are divided equally within each genre and time signature; new extra ones
  are for tuning.
- **Sets aren't compared with each other.** When songs are added or removed, score the previous
  version again on the new list, so that the timeline compares like with like.
- **The two parts are scored apart**, so that the many extra 4/4 songs don't hide how the rarer kinds do.
- **Balance** of the even part: genres equal; more 3/4, 6/8 and odd meters than in real life, because that is where
  the engine fails; every key, tempo range and common tuning present.
- Recordings, tabs and links never go into the repository.

The sets named `songs-0.1` in `scores.csv` are the 136 songs of versions 0.1.0 to 0.1.3, defined in
`bench/songs.py` and measured against community chord sheets. The scripts that measure are in `bench/`.
