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
