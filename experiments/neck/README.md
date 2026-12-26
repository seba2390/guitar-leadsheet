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

## First complete run and the cost of a wrong tuning

`neck92` versus `expanded92`, same 41 train and eight validation songs:
tuning 59.2 to 89.8%, capo 79.6 to 95.9%, string and fret 52.2 to 68.5%,
voicing pitches 59.9 to 63.5% and exact shape 12.8 to 19.0%. The cached run
took 54 s with four workers. **Rejected**: exact voicing on the 11 standard
guitars fell from 32.5 to 25.5%. On one train song, a low open tuning narrowly
beat both a high capo and ordinary tuning. The reference was standard; exact
voicing went from 88.3% to zero. No validation recordings were inspected.

On train, defaulting to standard within a factor of two in score support lost
two correct decisions net. Averaging separate halves did not help. Combining
the isolated pitch maps by geometric mean, or penalizing large shifts from
standard, also lost correct answers. Instead ask what a mistake would cost:
each semitone moves a note one fret. Average the displacement beyond one
hand's reach across strings and competing tunings, weighted by their softmax
support. Subtract that risk from each score, with no preference for a named
tuning. A clear winner has little risk. The train example recovered 87.1%
exact voicing in the engine with string listening off.

`experiments.neck.confirm` with this rule gave 38/41 instead of 37/41,
37 instead of 36 leaving one artist out, and 36 instead of 35 on each
alternating set of seconds. On 20 artist subsamples the mean went from
36.3 to 37.15 (range 35–38). The ranking is not a better calibrated
probability: negative log likelihood rose from 0.90 to 0.95. These are
development results after trying several costs, not independent estimates.
We regenerated all five transcription sets (497 s), made the listener
features again (43 s) and refit the readers before scoring the changed rule.

## Earlier engines on the same recordings

The chart uses the 43 admitted train and validation recordings in
`benchmark/progress.txt`, not the previous 91-song benchmark. We recovered
the [0.1.7 run](../clean/README.md) on those 43 with its historical folds.
The recordings passed today's checks; not all of its training material did.

For an earlier control, [replay.py](replay.py) runs the `v0.1.3` tag with
`tempo_choice=off`. Its tempo chooser learned from songs as well as GuitarSet
and the source artist lists overlap today's development set. There are no
verified artist-held-out weights for it. This is **not** an unmodified release
score. The two GuitarSet assets (FretNet and shape counts) match byte for byte.
That engine assumed standard tuning and no capo, so its tuning and capo
scores measure how often those defaults happen to work.

Reuse the separated mix without vocals, fixed network outputs and recording
clock, with the current admission checks, alignment and scorer. One train
recording took 5.9 s; all 49 train and validation recordings took 86 s with
four CPU workers. Only the fixed 43 enter the chart. On that panel the only
eligibility difference between the control and 0.1.7 is string and fret:
two more recordings reach 20 matches in 0.1.7. On the 34 common recordings
the means are 29.4 and 52.4%, respectively, and 68.0% for the 0.1.8 candidate.

## The 0.1.8 candidate

Keep `reach92`. Compared with the installed `expanded92` fit on the same
49 songs, every metric kept the same eligible recordings. The cached run
took 45 s with four workers. The app and all five evaluation bundles use
`cleanfast`, `cleaneven` and one refitted reader. We checked all 40 evaluation
files, all ten training lists and the fold of every reader transcription.

| Measure | Songs | Previous fit | First try | Selected | Validation, previous to selected |
|---|---:|---:|---:|---:|---:|
| Sounding tuning | 49 | 59.2 | 89.8 | 91.8 | 75.0 to 87.5 |
| Capo | 49 | 79.6 | 95.9 | 95.9 | 100 to 100 |
| String and fret | 42 | 52.2 | 68.5 | 70.9 | 61.4 to 72.7 |
| String, standard only | 18 | 64.4 | 65.4 | 67.5 | 83.4 to 83.3 |
| Notes F | 42 | 69.6 | 70.0 | 70.0 | 73.7 to 73.7 |
| Voicing pitches | 33 | 59.9 | 63.5 | 64.0 | 53.7 to 54.5 |
| Exact shape | 33 | 12.8 | 19.0 | 21.6 | 12.0 to 11.4 |
| Exact shape, standard only | 11 | 32.5 | 25.5 | 33.4 | 50.8 to 50.8 |

Tuning was right on 38/41 held-artist train songs and 7/8 validation songs.
`python -m experiments.clean.paired expanded92 reach92` gives a train tuning
change of +36.6 points (song SD 48.8; 95% artist interval +20.9 to +53.7).
Validation gained one song (+12.5, SD 35.4, interval 0 to +18.8). String
and fret gained 19.9 points on train (SD 38.2, +7.1 to +33.6) and 11.3 on
validation (SD 38.0, -2.0 to +18.9). Only four validation artists, six
eligible songs for notes and shapes and one for standard-only measures:
do not infer that the diagram or string gains generalize. Validation lost
0.6 points on exact shapes, 0.2 on standard strings and 0.1 on note recall
using unrounded means. No test songs were scored.

The [fixed 43-song comparison](../../benchmark/OVERVIEW.md) answers a
different question. Against 0.1.7, tuning rose 60.5 to 90.7, capo 79.1 to
95.3, string and fret 51.8 to 68.2, and notes F 68.2 to 69.3. Losses:
chord root 82.9 to 82.6, major/minor 79.5 to 77.9, sevenths 71.3 to 70.0,
note precision 70.1 to 69.1 and standard exact voicing 32.3 to 29.6 (eight
songs). These include changes before this refit; they are not all effects
of tuning. The chart subtracts the displayed one-decimal scores.

### Packaged Mac timing

With `49be591` copied by `app/script/copy-engine.sh`, the installed app
Python on an M1 Pro took **118.49 s for 235.53 s of audio** (1.99 times
real time). One confirmed train recording, timed only, not scored. Default
settings, Metal for separation, installed model downloads, fresh process
and empty song cache. Startup, extraction and separation took 36.98 s,
network analysis 58.90 s, chords and voicings about 13.3 s, rendering
through exit 9.29 s. All four pitch views were present. The eight-page
PDF opened and the Markdown, tab and analysis outputs were nonempty.
This measures local audio to sheet, not installation or a typical-song mean.
