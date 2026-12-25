# For agents working on this repository

Leadsheet turns a recording into a guitar lead sheet.

| Folder | What is in it |
|---|---|
| `leadsheet/` | The engine (Python). It ships with the app, so only what runs a song belongs here. [DEVELOPING.md](DEVELOPING.md) explains it. |
| `app/` | The desktop app (Rust, GPUI). |
| `benchmark/` | The songs the engine is measured on, and the scoring. Read [benchmark/README.md](benchmark/README.md) before you touch a score. |
| `models/` | How each network and small model is trained and tested, a folder each: [models/README.md](models/README.md). |
| `experiments/` | Tries that may not last, with what they gave. |

Tests are in a `tests/` folder of what they test.

## Never commit

The repository is public. Recordings, tabs (`.gp`, `.gpx`, their `.json`), `benchmark/data/`,
`models/stringnet/data/` and the names of people's machines stay out of it. Never fetch tabs from Ultimate Guitar: the maintainer supplies the files.

## Adding songs to the benchmark

The maintainer hands over new songs once in a while; there is no list of songs still to get.

1. Give each song its row in `songs.csv` (benchmark/README.md, Rules, says which split). `python -m benchmark import DIR` then takes in a folder of `X.gp` or `X.gpx`, each with its `X.gp.meta.json`.
   **Every song must have a real guitar part**, and the import checks it: a guitar with six strings or more that plays
   in at least 5% of the bars (`tabs.guitar_share`, `tabs.LITTLE`). Ultimate Guitar adds a track `@$Chords$@` to tabs
   without a guitar; nobody plays it, so it doesn't count. A song that fails is taken off `songs.csv`, and its files go to `benchmark/data/no-guitar/`. Don't put it back, and don't work around the check.
2. `python -m benchmark audio` finds the recording. Only a song whose recording is `confirmed` may be scored. If
   YouTube asks whether you are a person, stop and try another day.
3. Read what the import prints: `!` marks doubts, `REMOVED` the songs that left the list.
4. Update the statistics: `benchmark/train/data_statistics.md`, `benchmark/validation/data_statistics.md` and
   `benchmark/test/data_statistics.md` say how genres, time signatures, keys, tempos, tunings, capos and decades are
   spread in each split. **They must be updated whenever songs are added, removed or changed**: the import does it, and
   after any other change to `songs.csv` run `python -m benchmark overview`. Commit them with `songs.csv`.
5. Run the tests below, and score the previous version again on the new list before comparing versions.

## Scores and training

- Every song is in one split, `train`, `validation` or `test` (`split` in `songs.csv`); benchmark/README.md explains them.
- Models learn from train songs only. Study those one by one to decide what to improve.
- Validation songs choose between versions, by their averages. Never learn from them.
- Test songs are scored for a release only (`--set test`). Never tune on them, and never look at them one by one. Say
  every time they were scored.
- A train song is scored with models that never saw its artist (the five-fold models of `models/`).
- Compare versions on the same songs, with `python -m benchmark.compare OLD NEW`. A score may fall by about a point
  only if others gain several; name each such trade.
- Retrain in the order given in models/README.md: each model learns from what the ones before it make of the songs.
- A song must still take only a few minutes on a laptop.

## Tests

```bash
for t in $(git ls-files '*/tests/test_*.py'); do python -m unittest "$(echo "${t%.py}" | tr / .)"; done
python -m benchmark check
cd app && cargo fmt --check && cargo clippy --all-targets --locked -- -D warnings && cargo test --locked
```

`benchmark/OVERVIEW.md`, `benchmark/progress.svg` and the three `data_statistics.md` are generated (`python -m benchmark overview`); never edit
them by hand. A test fails when they are out of date.

## Releasing

The README is for users: keep it short, and put what developers need in DEVELOPING.md. A release that changes the engine adds
one set of scores, `python -m benchmark.run --record X.Y.Z` (benchmark/README.md, Rules), which the README's chart shows.

Work on `main`. Describe the changes under `## [Unreleased]` in CHANGELOG.md, then run `app/script/release.sh X.Y.Z`
(first with `--dry-run`); GitHub builds and publishes the rest. Only release when the maintainer asks for it.
