# Benchmark

The songs the engine is measured on, what they are like, and how each version scored.
[OVERVIEW.md](OVERVIEW.md) shows the balance of the songs and the scores over time.

| File | What it is |
|---|---|
| `songs.csv` | One line per song. The only definition of what is in the benchmark. |
| `scores.csv` | One line per score of a version: date, version, set, metric, value. Lines are only added. |
| `OVERVIEW.md` | Tables made from those two. Never edited by hand. |
| `data/` | Each song's `<id>.gp` and `<id>.json`. Local only, never committed. |
| `links.txt` | Where each song's tab is, in the order of `songs.csv`. Local only. |

```bash
python -m benchmark             # check both files and print the balance
python -m benchmark overview    # rewrite OVERVIEW.md
python -m benchmark missing     # songs whose files aren't in data/ yet
python -m unittest benchmark.test_benchmark
```

## Columns of songs.csv

| Column | Meaning |
|---|---|
| `id` | `artist-title`, as in the tab's link. Names the files in `data/`. Never changes. |
| `artist`, `title` | For people to read. |
| `genre` | One of twelve; the names are in `catalog.py`. |
| `year` | First release of this recording. Empty: not known. |
| `meter` | `4/4`, `3/4`, `6/8`, ..., or `mixed` when it changes within the song. |
| `key` | As it sounds, not as fingered with a capo. |
| `bpm` | Of the beat that is felt: the dotted quarter in 6/8 and 12/8. |
| `tuning`, `capo` | Of the main guitar. |
| `split` | `tuning` or `heldout`, see below. |
| `traits` | `estimate`: year to capo were filled in from memory. `file`: read from the song's own files. |

**Estimates only serve to balance the list.** Nothing may be scored against a song whose traits
are still `estimate`; its own files replace them first.

## Rules

- **Held-out songs are never tuned on.** They are scored for a release, not while trying things out.
  Every time they are scored counts, and is mentioned with the result.
- **A song keeps its split.** New songs are divided evenly within each genre and time signature.
- **Sets aren't compared with each other.** When songs are added or removed, score the previous
  version again on the new list, so that the timeline compares like with like.
- **Balance**: genres equal; more 3/4, 6/8 and odd meters than in real life, because that is where
  the engine fails; every key, tempo range and common tuning present.
- Recordings, tabs and links never go into the repository.

The sets named `songs-0.1` in `scores.csv` are the 136 songs of versions 0.1.0 to 0.1.3, defined in
`bench/songs.py` and measured against community chord sheets. The scripts that measure are in `bench/`.
