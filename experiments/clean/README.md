# Clean benchmark restart

## Cache the two sets of overtone features

A profile of the first train recording showed 12.76 seconds in two calls to
`stringnet.pictures` on a repeat run. The whole first run took 32.78 seconds,
including 2.92 for alignment and 3.98 for separation. The next two recordings
took 14.70 and 16.27 seconds cold. These are server times.

Try `python -m benchmark.run --opt cache_pictures=1 --tag cached` twice.
The tuning listener and the string listener get separate entries because they
hear different notes. Each entry checks the samples, ordered notes and extractor
source. The app leaves this off. The space cost depends on note count, about
92 MB combined for the first song. `--fresh` ignores these entries.

Keep for repeated experiments. Three train songs took 28.73 seconds without
this cache and 10.66 with it in the same process, after warmup. With ten
workers the 43 songs took 57 seconds filling the cache and 30 reusing it.
All per-song scores, alignment tightness and reported key, tempo and meter
matched the uncached run exactly. This does not measure laptop performance.

## Historical baselines

Both versions trained on material outside today's admitted list. Treat both
as contaminated. We used the current checklist and scorer, the same newly
extracted audio features and the corresponding historical artist folds for
train. For 0.1.7 the validation run used the chord and key folds as those
models predate the split. No test songs were scored.

| Metric (%) | Eligible | 0.1.7 | 1fe33c3 |
|---|---:|---:|---:|
| Chord root | 30 | 82.9 | 82.9 |
| Major/minor | 30 | 79.5 | 79.1 |
| Sevenths | 30 | 71.3 | 71.0 |
| Key | 43 | 86.0 | 86.0 |
| Meter | 43 | 81.4 | 81.4 |
| Tempo | 43 | 81.4 | 81.4 |
| Key or related | 43 | 89.3 | 88.8 |
| Tempo including half/double | 43 | 90.7 | 90.7 |
| Notes played | 36 | 70.1 | 69.9 |
| Guitar notes found | 36 | 69.6 | 70.4 |
| Beats F | 36 | 85.1 | 85.1 |
| Bar lines F | 36 | 74.2 | 74.2 |
| Notes F | 36 | 68.2 | 68.6 |
| String | 15 | 59.7 | 61.3 |
| Exact voicing | 8 | 32.3 | 32.3 |
| Voicing pitches | 27 | 61.6 | 61.9 |
| Sounding tuning | 43 | 60.5 | 67.4 |
| Capo | 43 | 79.1 | 88.4 |
| String and fret | 36 | 51.8 | 56.5 |
| Exact shape, all tunings | 27 | 12.1 | 12.3 |

Only one validation song contributes to string accuracy. Use the train
artist folds for evidence of variation and report that limitation.

The tuning and capo gains are on train only. On validation both versions got
5/6 tunings and 6/6 capos. Key went from 5/6 to 3/6. String and fret went
from 73.5 to 69.0 on four songs (paired change -4.4 points, sample SD 14.9).
These are not results of retraining.

Use `python -m benchmark.compare v017 current` for the matched means and
`python -m experiments.clean.paired v017 current` for the two splits.
The latter refuses missing songs or different metric coverage. SD is the
sample standard deviation of paired changes in percentage points. Intervals
resample whole artists 10,000 times, retaining the song weighting. These
describe the measured set, not uncertainty from training or repeated selection.
Six validation songs represent just four artists.

| Historical change (points) | Train, 95% artist interval | Validation, 95% artist interval |
|---|---:|---:|
| Notes F | +0.6 [-0.3, +1.5] | -1.1 [-3.1, 0.0] |
| String | +1.9 [-3.9, +8.0] | -1.5 (one artist) |
| Tuning | +8.1 [-2.8, +20.6] | 0.0 (no changes) |
| Capo | +10.8 [+2.6, +22.2] | 0.0 (no changes) |
| String and fret | +5.9 [-4.7, +16.4] | -4.4 [-19.3, +6.6] |

## First clean fit

Start in an empty training workspace. Keep the checked tabs, recordings and
new benchmark features, but no old folds, song clips or learned weights.
`python -m experiments.clean.prepare ARCHIVE` takes a local SynthTab pickle,
not audio. It also converts the freshly separated train stems and alignments
for `models.stringnet.songs`. Use the same exclusion list for all listeners.
Reject ambiguous names and title variants even at the cost of false matches.
Of 22,388 local entries, 22,192 remained, including 29,716 standard guitar
parts for reader practice. This is a name check, not audio identification.

Fresh inputs: 9,166 clips from 34 of 37 train songs, 62,471 GuitarSet clips
before filtering and 55,143 computed clips from 3,000 instruments. Outside
sources: [GuitarSet](https://zenodo.org/records/3371780) (CC BY 4.0)
and [SynthTab](https://github.com/yongyizang/SynthTab) (CC BY-NC 4.0).
No old band mixtures or extra song pools. The existing FretNet and shape
counts come from GuitarSet (historical trainers `bench/train_fretnet.py`
and `bench/learn_shapes.py`). Exclude the old solo tempo chooser: it also
learned from pop songs. The fixed audio front end is listed in
[DEVELOPING.md](../../DEVELOPING.md).

Trainer diagnostics, **not** benchmark scores:

| Model | Input | Diagnostic | Time including app fit |
|---|---|---|---:|
| Notes | 32 aligned songs, 181,603 candidates; no MuScriptor | F at 0.28: 66.6 first pass, 66.8 second | 78 s |
| Chords | 25 songs with chord labels | root 79.2%, name 51.2% | 69 s |
| Key | 37 songs, including retuned audio | 86.5% | 16 s |
| Tuning finder | 32 aligned songs | 18/32 correct, versus 14/32 always standard | 5 min 39 s |
| Fingering | 37 tabs, 32 aligned songs | 69.9% correct strings on matched main guitar notes, given tuning, before hand placement | 3 min 05 s |
| Shapes | 1,790,509 chords from 20,533 SynthTab songs | 56.0% exact on held-out synthetic material | 22 min 08 s |
| Voicing | 23 eligible songs | 83.4% correct on whether a pitch is held | about 1 min |

The song diagnostics use five artist folds. Shapes has one shared model:
it trained for 27,000 steps without any benchmark songs.

The note chooser's second pass used to learn from predictions of models
that could have seen the outer fold. Fit ten first-pass models that each
omit two folds to prevent this. No gain attributed to the change. In the
same run, thresholds 0.24 and 0.32 gave second-pass F of 66.9 and 66.6;
leave the threshold unchanged pending end-to-end comparison.

### Repeating the fit

In a dedicated workspace with the checked features and rebuilt clips above:

```bash
python -m models.notes.train --jobs 10 --save
for m in chords key; do
    python -m models.$m.train --jobs 10
    python -m models.$m.train --jobs 10 --save
done
python -m models.tuning.train --net --save --jobs 12
python -m models.fingering.train --save --at-once 3 --jobs 10
python -m models.shapes.train --jobs 12
python -m models.voicing.train --jobs 10
python -m models.voicing.train --jobs 10 --save
python -c 'from benchmark import catalog; print(*(s.id for s in catalog.train_songs()), sep="\n")' > train.txt
python -m models.tuningnet.songs train.txt --jobs 16
python -m models.tuningnet.spectra --jobs 16
python -m models.tuningnet.practice --jobs 20
python -m experiments.clean.listeners
```

The shared tuning and shape networks now use simulated note confidence:
beta(3,2) for guitar, beta(2,3) for other players, beta(1,5) for errors,
scaled to 0.08–1. This is a starting hypothesis, not an optimized choice.
There were 156,204 practice examples for the finder and 156,202 passages
for the judge. No outside real tabs were used for the judge.

To score fold k, the entire pipeline that creates that model's inputs
excludes k, even for examples from other folds. Those examples can be
in-sample for earlier stages. This differs from app fitting, which uses
out-of-fold examples. Five separate sets of tuning inputs each cover the
same 32 aligned songs. Only one set of raw spectra is needed.

The tuning finder got 13/14 standard, 1/5 capo, 2/4 lower, 0/1 drop and
2/8 open. The low-note network alone got 12/32 tunings right; combining it
with the finder got 15/32, down from 18/32. This check does not include
the ears, judges or final calibration.
