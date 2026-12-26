# Which strings are actually ringing?

Experiments on the expanded fit. No release or test scoring. Keep this cache local,
in a clean workspace for one immutable fit. Set `LEADSHEET_SUPPLEMENT=train-artists`.
Use `python -m experiments.expanded.guard python -u -m MODULE` for long runs.

## Reproduction

- `experiments.expanded.diagnose` took 122 s. The same 46/49 targets were
  available and shortlisted. The 17 other mistakes were ranking failures.
  Identical inputs to the five judges gave 96/132 seen decisions and 12/33
  held-out decisions, repeated measures on the same 33 recordings. The archived
  perfect-note control got 4/36, with the audio and confidences changed too.
  All five fold coefficients were positive (0.224 to 0.327) against -0.0157
  in the app. Each fold calibrates on its own training predictions. Simply
  substituting other folds' votes would let those models carry the outer
  artist into calibration.
- `experiments.neck.cache --limit 3` profiled three train songs. Of 17.6 s,
  7.4 went to tuning, 3.4 to note selection. Stop after the tuning call, reuse
  overtone pictures and sort by artist fold to reuse weights. Run again without
  the limit to resume. Remaining 38 took 124 s in one process. Peak PyTorch
  allocation 513 MiB, total cache about 100 MB. Every decision checked against
  expanded92 and finder92. No validation features cached. Delete only this
  experiment's cache before using a different fit.
- `experiments.neck.evidence` reproduces 25 → 25 → 20 → 23 correct.
  LowNet fixes three and breaks eight, the judge fixes six and breaks three.
  On validation LowNet fixes two and the judge changes none. Top 1/2/3/5/10
  on train are 23/30/32/35/36 of 41. The four standard misses and one lowered
  miss have zero open notes in their tabs. In contrast all seven open tunings
  use open strings for at least a third of their notes. In two missed open
  tunings the lowest note occurs six times or fewer. One other open tuning
  has just three matched, confident attacks at its minimum, with loose timing.
  In the missed drop tuning 43 of 67 such attacks were found. Reference
  alignments for five songs fall below the benchmark's note threshold.
- On 22 aligned train songs with over ten positive and ten negative low
  detections (MIDI 28–45), mean within-song AUC was 0.699 for note confidence,
  0.761 for LowNet attack, 0.812 for the finder's partial-based classifier.
  These measure agreement with onset matches, so missed or late attacks count
  against the classifier. A separate low-D unit test exposed extrapolation.
  The fourth log ratio was 3.93 standard deviations below average and the
  square alone added 1.90 to the guitar log odds. Limit the four standardized
  share features to three deviations before squaring. For candidates at
  MIDI 28–47 over the aligned songs the mean classifier Brier score went
  from 0.13396 to 0.13388. This is a tail safeguard, a negligible average change.
- The previous SynthTab filter excludes benchmark titles but includes other
  titles with the same normalized artist (35 train, 75 validation and 173
  test artist matches). This is separate from backing-track isolation and
  from the artist folds of the recorded lessons. Do not describe the old
  shared symbolic pretraining as fully artist-disjoint.

## A vote per second

The idea: a player's open strings may keep ringing even when no single note
is transcribed confidently. Pool each pitch over one second in both pitch
networks on each of two stems. Look for several ringing strings, a convincing
lower limit and evidence that survives separation. Try a capo only when it
explains more than ordinary tuning. No song identity, tab or artist is an
inference input. The interval families and penalties were developed on train;
even the held-artist numbers below are development results.

`experiments.neck.profiles` caches the four views for admitted lessons only.
`experiments.neck.ranking` got 22/41 with whole songs, 24 with passages,
28 with breadth, 30 with the floor and 32 with the combined early rules.
`experiments.neck.relative` tried two small networks on 78 common tunings.
Two seeds of `pattern` got 22 and 22, their mean scores got 24; `strings`
got 22 and 23, their mean got 23. Neither justified a larger run.
The selected linear ranker has 48 coefficients and learns on the original 190
answers. Fixed interval families (fourths, fifths and paired drones) extend
the search to 380 distinct sounding guitars without extra learned classes.

`experiments.neck.confirm` checked the installed folds against independent
fits. Correct on train: rules alone 30/41, fitted on the original vocabulary
35/41, extended search 37/41 (15 fixes and one loss against 23), capo 39/41.
The folds gave 7/8, 7/8, 10/10, 4/6 and 9/9. First and second halves alone
gave 30 and 33; alternating seconds gave 35 each. Leaving one normalized
artist out at a time gave 36/41. Twenty fits keeping 80% of training artists
got 35 to 37. These checks do not use validation songs.

## Refit

Start from the [expanded run](../expanded/README.md) with its fixed frame
caches, checked acoustic clips, `first`, `habit` and computed stretch prior.
Use a fresh workspace without old completion markers, transcriptions, bands
or symbolic archives. Keep `LEADSHEET_SUPPLEMENT=train-artists` throughout.
Run `experiments.neck.strict PATH_TO_TITLE_FILTERED_ARCHIVE` before refitting
fingering and shapes. Excluding missing or overlapping normalized artists
left 20,226 of 21,850 entries, including 26,973 standard guitar tracks.
Refit fingering (folds and app) and shapes with the expanded recipe.

Run `experiments.neck.rebuild inputs` then `experiments.neck.rebuild reader`
under the disk guard. The fallback finder also needs the new archive. The
profile fit used 134 lessons with supported targets and complete seconds,
104/96/114/114/108 in the five training partitions. No second may bridge
two admitted passages. The two string listeners omit the old synthetic band
clips. The reader learns on strict symbolic practice and the new engine's
transcriptions, each with its own upstream fold.

For that preparation, stop after tuning and FretNet instead of building the
whole sheet. On four train examples (whole/passage, original/retuned), the
same notes, times, confidences, FretNet costs, tuning, capo and cents took
4.49 s instead of 21.92 s. All 143 frame arrays and targets also matched the
original cache after enforcing single-passage windows.

## What happens to chord diagrams?

`experiments.neck.grips` holds the predicted pitches and segment boundaries
fixed and changes only the shape search. Run it with the new weights and
the beam decoder from `97342c0` for the control. The groups are defined by
the **predicted intervals**, not by the answers. Both are train only; the
final string reader is off since the diagrams don't depend on it.

| Search (12 altered-interval songs) | Voicing pitches | Exact shape |
|---|---:|---:|
| Learned beam | 41.53 | 5.04 |
| Reachable grips by pitch overlap | 67.00 | 18.59 |
| With mild hand preference | 68.07 | 22.15 |
| With stronger hand preference | 67.82 | 21.75 |
| Whole library, overlap alone | 67.82 | 18.64 |
| Whole library, existing prior at 0.025 / 0.10 | 67.31 / 65.22 | 19.60 / 20.92 |
| Integrated reach filter on the existing library | 68.12 | 22.15 |

Use the library's existing finger and barre rules. Count a pitch only once
even on paired strings, and mildly prefer open strings, low hand positions,
short stretches and few gaps. With `--standard` (15 songs) the mild hand
preference improved pitches 63.29 to 65.50 but lost exact shapes 19.52 to
17.01. Keep the learned beam for standard intervals, including a uniform
shift or capo. The first 50-chord screen of both libraries took 0.29 s
beside 4.89 s for the cached engine.
