# Can the recording identify the guitarist?

Keep the default at `12d50b5`. The most useful distinction was between
**ranking attacks of the same pitch** and **deciding how many to write**.
The fingerprint helped one ranking diagnostic. It did not improve complete
TAB. The small gain from using a joint reader for placement alone was
sensitive to the artists and did not resolve high frets.

## Control

The [earlier replay](../attacks/README.md) defaults to the old decoder.
Here the first placement feeds diagrams, then the engine follows the hand
and places final TAB. Check that order, the alignment, eligibility and all
official scores against the private development control. The unmodified
engine also reproduced all 49 rows exactly. The 41 train recordings include
36 tight enough for notes, by 33 artists, 17 eligible for standard string
and 27 for shape. The eight validation recordings had six eligible for
notes. Their aggregate Notes F was 73.70 and string and fret 75.07. Across
both splits these were 70.4 and 78.7 on 42 recordings. No experimental
variant qualified for validation. No test run or release.

For each train recording, use the benchmark window and one-to-one
100 ms pitch/onset match on recording time. Official precision credits
any non-vocal part. Main precision counts only matches to the main guitar.
Both use main recall. For exact TAB the numerator also requires the same
string and fret. Divide by **all** emitted notes for precision and **all**
main reference notes for recall. Compute each F before averaging songs.
All scores below are percentages.

| 36 aligned train | Notes P | R | F | Main P | Main F | TAB P | R | F | String and fret | Shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 69.52 | 72.21 | 69.81 | 53.45 | 58.61 | 43.90 | 58.89 | 48.06 | 79.28 | 23.91 |
| Template 0 | 70.26 | 70.74 | 69.53 | 53.77 | 58.38 | 44.00 | 57.03 | 47.69 | 78.30 | 23.99 |
| Template 1 | 70.27 | 70.78 | 69.55 | 53.81 | 58.39 | 43.98 | 57.33 | 47.66 | 78.49 | 23.86 |
| Template 0, filter only | 71.72 | 69.93 | 69.79 | 55.01 | 58.81 | 44.98 | 56.15 | 47.96 | 77.98 | 23.81 |
| Stroke + template, placement 0 | 69.48 | 72.26 | 69.81 | 53.47 | 58.65 | 43.91 | 59.08 | 48.13 | 79.47 | 23.91 |
| Stroke + template, placement 1 | 69.53 | 72.24 | 69.82 | 53.50 | 58.65 | 44.00 | 59.13 | 48.20 | 79.56 | 23.91 |

Main recall falls from 86.05 raw to 83.61 hints, 74.37 kept, 72.21
placed and 58.89 exact. 5.75 raw proposals per reference. Of emitted
notes 16.06% match only another player, 30.49% neither. Of the latter,
3.08% are near a same-pitch reference attack, 23.47% an octave away,
3.08% a twelfth above, 11.79% near a release without an attack. These
overlap and missing labels can explain some. Of final main matches 16.56%
are over 50 ms out. Recall on same-pitch repeats within 250 ms is 62.14%.

| Reference intervention for diagnosis only | Notes F | TAB R | TAB F | String and fret | Shape |
|---|---:|---:|---:|---:|---:|
| Main matches from kept | 84.29 | 58.84 | 66.13 | 76.58 | 32.42 |
| Main matches from raw, floor confidence just above KEEP | 91.71 | 65.77 | 70.27 | 75.81 | 33.62 |
| Same selection at confidence one | 91.98 | 66.85 | 71.33 | 76.84 | 36.70 |

Even perfect selection by the reference can change the register and
hurt placement. These are separate interventions with fresh matching,
not predictions of what a learned selector can achieve.

## Enrollment and mixtures

[GE2E](https://arxiv.org/abs/1710.10467) and
[VoiceFilter](https://arxiv.org/abs/1810.04826) suggest comparing a query
with separate enrollment audio. Here no clean example is supplied.
Choose one strong attack per second from agreement of wide and isolated
views, sustained frames, local harmonic contrast and a coarse playable
range and stroke check. Median 179 anchors per recording. Look at six
moments from 60 ms before to 340 ms after, 12 partials, neighboring bins
and stereo balance, in the mix and estimated guitar. Compare relative
levels, rise and decay. Allow several timbres through the four nearest
remote examples and also compare across pitches. Exclude anchors within
six seconds or cosine similarity at least .985. Abstain with fewer than
six usable anchors or little agreement between the closest two.

The [previous band practice](../expanded/README.md) changed the listener.
Here we keep the real performance and inject distractors **before** both
Demucs passes, then extract new maps and spectra. Reviewed the 360 local
GuitarSet directories and [generator options](../../models/stringnet/band.py).
Use the repository's [computed guitar](../../models/stringnet/made.py)
with pick variation and bends, and elementary bass, piano, drum, voiced
vowel and harmonic sounds. Vary pan, gain, EQ, saturation, echo and 165 ms
repetitions. Each 40-second excerpt is inside one admitted whole train
recording, on the engine clock, with the original artist fold. The backing
is a real mix. Neither separated signal is a clean label.

3,926 injections in 36 excerpts. Mask 956 pitched events near same-pitch
main attacks, leave percussion unlabelled, keep 1,985 identifiable injected
rivals and 11,248 main matches. No training on an unmatched injection.
This favors positives in the augmented batches. It does not isolate a
separator effect or establish what more realistic sources would do.

## Joint prediction and physical feedback

[Onsets and Frames](https://arxiv.org/abs/1710.11153),
[TabCNN](https://archives.ismir.net/ismir2019/paper/000033.pdf) and
[unaligned supervision](https://arxiv.org/abs/2204.13668) motivated separate
sustain, string and fret losses and explicit uncertainty. Use fixed maps
and local audio without fitted upstream decisions. Predict main, other and
unmatched outcomes, downweight unmatched to .85, and mask all three
auxiliary losses except on main matches. The stroke version pools eleven
neighboring proposals with relative time and pitch. Each fit uses 450
updates of 1,024 examples, replacing 64 with mixtures where specified.
Only the evaluated fold's excluded-artist chooser enters the inference
blend. Give 45% weight to main plus .35 times other, leave KEEP unchanged
and retain the original band evidence for harmony. For placement add half
the string negative log likelihood after hand tracking.

[DisMix](https://arxiv.org/abs/2408.10807) motivates checking pitch
confounds. Before placement on 36 train songs, Notes F was 70.28 for
the current chooser, 69.98 with local audio alone, 69.98 with templates,
69.99 with pitch similarity, 70.04 shuffling affinities within the recording
and 70.00 with a different artist's anchors outside both folds. Adding
mixtures gave 69.75 without templates and 69.67 with them. Template
recovery alone gave precision/recall 67.09/75.32, filtering alone
71.05/71.63, against 68.50/74.37. The stroke version with templates
scored 69.97 and 70.01 in two seeds.

**Where the signal survived.** Match a main proposal to an other-only
proposal in the same song at exactly the same pitch within .2 log amplitude,
without reuse. On 5,434 pairs across 25 songs with at least ten pairs,
mean within-song ranking accuracy was 68.61% local, 70.72% with templates,
69.19% with another artist and 68.09% shuffled. The template's nearest
examples alone gave 68.45%, or 67.49% excluding pitches within two
semitones. This controls for recording, pitch and approximate level, not
every production difference. Swapping confidence within pitch to preserve
counts still lost TAB F on the panel. Anchor main-match rates ranged from
8.3% to 99.5%, median 76.7%. A strong isolated attack is not a guarantee
of ownership. A next experiment should estimate when to trust enrollment
from independent evidence before changing the selector.

Physical feedback uses a frozen automatic first pass. Compare candidate
strings to neighbors within 380 ms back and 320 ms ahead. Allow ringing
open strings, penalize displacing sustained notes, reward recurring strokes
and test optional diagram support. The complete version reassigns all
simultaneous pitches to unique strings under a reach constraint, comparing
the best stroke with and without the candidate. Only marginal proposals
are rescored. A separate placement probe votes by other occurrences
of the same pitch, with or without acoustic similarity.

## Representations

[MERT-95M](https://huggingface.co/m-a-p/MERT-v1-95M) provides 75 Hz
features (about 13 ms steps) with five seconds of context, CC BY-NC 4.0.
Its 20,000 training hours do not establish artist exclusions here. The
[BEATs](https://github.com/microsoft/unilm/tree/master/beats) and
[PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) AudioSet
models also lack verified exclusions here. None is on the outside data
list. No weights or data imported, no redistribution. Instead pretrain
five small 32-dimensional encoders with contrastive matching of two
independently masked and perturbed views of a patch. Use only admitted
passage artists absent from **all** whole train songs, also excluding
the evaluation fold. Require the complete listening interval inside one
passage with admission margins. Freeze each encoder before enrollment.
A separate supervised two-tower probe learns similarity to eight remote
anchors from matched main and other outcomes.

| Six train recordings, final output | Notes P | R | F | Main F | TAB R | TAB F | String and fret | Shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 78.55 | 80.28 | 79.24 | 72.15 | 67.62 | 60.48 | 85.44 | 28.50 |
| Local | 78.86 | 79.69 | 79.19 | 71.95 | 66.90 | 60.08 | 85.09 | 26.70 |
| Local + mix | 77.23 | 80.33 | 78.67 | 71.20 | 67.31 | 59.28 | 84.82 | 25.76 |
| Template | 78.49 | 80.17 | 79.25 | 72.02 | 67.40 | 60.22 | 85.21 | 28.03 |
| Template + mix | 77.18 | 80.00 | 78.45 | 71.09 | 67.13 | 59.30 | 84.99 | 26.32 |
| Stroke | 78.36 | 79.71 | 78.94 | 71.66 | 66.78 | 59.73 | 84.83 | 25.54 |
| Stroke + template | 78.24 | 79.74 | 78.90 | 71.69 | 66.93 | 59.87 | 85.02 | 26.09 |
| Also mix | 76.80 | 80.13 | 78.29 | 70.91 | 67.19 | 59.15 | 84.87 | 26.74 |
| Stroke + template + strings | 78.23 | 79.77 | 78.91 | 71.71 | 67.12 | 59.99 | 85.28 | 26.09 |
| Stroke + template, placement only | 78.57 | 80.32 | 79.26 | 72.18 | 67.68 | 60.50 | 85.47 | 28.50 |
| Hand | 76.65 | 81.53 | 78.85 | 71.51 | 68.48 | 59.74 | 85.02 | 27.12 |
| Hand + diagrams | 75.45 | 82.26 | 78.55 | 71.01 | 69.09 | 59.24 | 84.92 | 26.69 |
| Complete stroke | 77.36 | 80.97 | 78.97 | 71.73 | 68.02 | 59.95 | 85.08 | 27.69 |
| Complete + diagrams | 76.89 | 81.41 | 78.93 | 71.58 | 68.47 | 59.87 | 85.13 | 26.89 |
| Template + complete | 77.26 | 80.81 | 78.93 | 71.56 | 67.96 | 59.81 | 85.16 | 26.86 |
| Within-pitch swap | 78.15 | 80.08 | 78.92 | 71.92 | 67.42 | 60.25 | 85.45 | 29.05 |
| Frozen encoder | 78.22 | 80.31 | 79.18 | 71.95 | 67.52 | 60.16 | 85.18 | 27.49 |
| Stroke + frozen | 78.17 | 79.99 | 78.99 | 71.77 | 67.07 | 59.89 | 84.86 | 27.70 |
| Also mix | 77.06 | 80.52 | 78.66 | 71.32 | 67.41 | 59.41 | 84.73 | 28.23 |
| Two towers | 77.87 | 80.21 | 78.95 | 71.63 | 67.58 | 59.93 | 85.38 | 26.50 |
| Two towers + mix | 76.17 | 81.02 | 78.43 | 70.89 | 68.12 | 59.10 | 85.08 | 26.79 |

## Placement ablations and uncertainty

The joint model can advise only the final string costs. Keep every input
attack and its confidence fixed. The final placement can still leave out
a different note in an unplayable stroke.

| Train, placement only | Notes F | Main F | TAB F | String and fret | Standard string | Frets 9+ | Below 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 69.811 | 58.607 | 48.063 | 79.282 | 79.294 | 60.02 | 81.52 |
| Same-pitch votes | 69.745 | 58.575 | 48.089 | 79.406 | 79.409 | 60.08 | 81.69 |
| Weight by timbre | 69.776 | 58.590 | 48.115 | 79.444 | 79.458 | 60.26 | 81.67 |
| Template | 69.814 | 58.642 | 48.157 | 79.509 | 79.655 | 60.20 | 81.86 |
| Stroke | 69.806 | 58.638 | 48.178 | 79.560 | 79.628 | 59.99 | 82.01 |
| Stroke, seed 1 | 69.795 | 58.628 | 48.160 | 79.555 | 79.798 | 59.85 | 82.02 |
| Stroke + template | 69.813 | 58.646 | 48.125 | 79.468 | 79.425 | 59.77 | 82.00 |
| Stroke + template + mix | 69.802 | 58.643 | 48.238 | 79.645 | 79.668 | 59.62 | 82.11 |
| Stroke + frozen | 69.833 | 58.667 | 48.223 | 79.620 | 79.749 | 60.22 | 82.10 |
| Stroke + frozen, seed 1 | 69.825 | 58.654 | 48.252 | 79.720 | 80.058 | 59.87 | 82.13 |
| Stroke + frozen + mix | 69.806 | 58.640 | 48.271 | 79.754 | 79.975 | 59.90 | 82.25 |
| Stroke + frozen + mix, seed 1 | 69.812 | 58.648 | 48.227 | 79.678 | 79.976 | 60.01 | 82.01 |

Fret groups require 20 matches in range (14 and 33 songs respectively,
including wrong tunings). With stroke + template, string-and-fret changes
were +0.39, +0.10, −0.08, −0.21, +0.72 points by fold. Artist mean
+0.19, SD 1.81, paired 95% interval −0.47 to +0.77. Seed 1 gave +0.30,
interval −0.10 to +0.82. Removing the two largest gains leaves −0.07
and +0.04. A stroke reader without templates also helped slightly.

With stroke + frozen + mix the seed 0 string-and-fret changes by fold were
+0.47, +0.07, +0.80, +0.04 and +0.94. 16 of 33 artists improved, mean
+0.505, SD 1.66, interval +0.001 to +1.117, +0.17 without the two largest
gains. Exact TAB F gained +0.22 by artist (+0.003 to +0.49), +0.06 after
removing two. Main F changed +0.035 (−0.026 to +0.106). Intervals resample
artist means 10,000 times with seed 17. They do not account for trying
multiple methods or for training variability.

Repeating that fit with seed 1 gave +0.42, +0.06, +1.12, −0.04 and
+0.30 points on string and fret by fold. Artist mean +0.42, SD 1.52,
interval −0.01 to +1.01, +0.14 without the two largest gains. TAB F
interval −0.03 to +0.41. Across both seeds the song means were 79.72
string and fret (+0.43), 48.25 TAB F (+0.19), 69.81 Notes F and 58.64
main F. Only about 0.16 of that 0.43 exceeds the stroke-only control.
This is too little evidence to add another inference model or to choose
among variants on six eligible validation recordings.

No placement-only change to chords, shapes, tuning, capo, key or rhythm.
Reranking with templates instead lowered standard string from 79.29 to
77.69/78.49, voicing pitches 66.16 to 65.93/65.97 and standard exact
voicing 31.68 to 31.42/31.74. Major/minor and sevenths moved at most
0.03 points. Filtering alone lost 1.94 standard string, 0.34 exact
voicing and 0.20 voicing pitches. Root 81.60, tuning 92.68, capo 95.12,
key 90.24, meter 78.05, tempo 80.49, beat F 82.87 and downbeat F 74.27
were unchanged in those comparisons. No downstream refit or promotion.

## Reproduction

Use a fresh private workspace for each input revision. Start with the
source at this commit, the control's 40 fold files, 10-entry ledger, app
weights, confirmed development inputs and fixed front-end caches. Keep
the development-only result as `benchmark/data/results/drone019.json`.
No test results, historical completion markers or links. Check the
snapshot's asset hashes, admission tables, audio, tabs, clocks and caches
before reuse. Here all 33 manifest entries matched, all 40 folds matched
the frozen fit byte for byte and 3,095 local input file hashes were
checked again. The pool was 41 whole songs and 102 guitars from 91
passage recordings, with no normalized artist crossing folds. Only whole
songs provide supervised targets. No synthetic source, training row,
normalization or encoder fit uses the outer fold. No stacked training
on the chooser's or string reader's answers.

The fixed [Demucs](https://github.com/facebookresearch/demucs) models
already used by the engine were read offline. Revisions and weight SHA-256
for [four sources](https://huggingface.co/adefossez/HTDemucs/tree/cbc8a9b1a87023b7fd74e7b3412e6321c0eab003)
and [six](https://huggingface.co/adefossez/HTDemucs-6s/tree/3c5ee475be622df764938de97e4281a7b07ffa58)
respectively were `cbc8a9b1a87023b7fd74e7b3412e6321c0eab003` /
`d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd`
and `3c5ee475be622df764938de97e4281a7b07ffa58` /
`d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411`.
Dettato and guitar-network files matched their engine SHA-256 constants.
The artist exclusion here concerns our fits. We cannot establish it for
the inherited fixed networks. See also the reference implementations of
[TabCNN](https://github.com/andywiggins/tab-cnn) and
[Onsets and Frames](https://github.com/magenta/magenta/tree/main/magenta/models/onsets_frames_transcription).

Keep one immutable `benchmark/data/attribution` per run. Start over on any
source, setting, recording, clock, split or weight change, including the
first pass, pretraining and all dependent predictions. The verifier
recomputes the real input hashes and checks the mixture and prediction
joins. The engine's picture cache checks the samples, ordered notes and
extractor. Disable it for changed selections. Use an empty temporary
directory for each mixture. Restrict new separation to one job here.

```sh
export PYTHONPATH=. LEADSHEET_SUPPLEMENT=train-artists HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
guard() { python -m experiments.expanded.guard python -u -m "$@"; }
probe() { guard experiments.attribution."$@"; }

probe replay one --profile
probe replay panel
probe replay budget clean recover perfect --all --jobs 6
guard benchmark.run --tag reproduced --jobs 4 > reproduced.log
guard benchmark.compare drone019 reproduced
guard benchmark.compare drone019 reproduced --set validation
probe audio
probe mixtures
probe pretrain
probe train plain mix tone tonemix pitch wrong shuffle seq seqtone seqtonemix ssl seqssl seqsslmix pair pairmix
probe train tone seqtone seqssl seqsslmix seq --seed 1
probe verify plain0 mix0 tone0 tonemix0 pitch0 wrong0 shuffle0 seq0 seqtone0 seqtonemix0 ssl0 seqssl0 seqsslmix0 pair0 pairmix0 tone1 seqtone1 seqssl1 seqsslmix1 seq1
probe screen --capture --all
probe screen --all plain0 tone0 pitch0 wrong0 shuffle0 mix0 tonemix0 tone0+recover tone0+filter
probe contrast
probe replay pilot plain0 mix0 tone0 tonemix0
probe replay physical hand hand+diagram tone0+hand
probe replay competing hand+stroke hand+stroke+diagram tone0+swap tone0+stroke timbre habit
probe replay joint seq0 seqtone0 seqtonemix0 seqtone0+strings seqtone0+place
probe replay frozen ssl0 seqssl0 seqsslmix0 pair0 pairmix0
probe replay alltones tone0 tone1 tone0+filter seqtone0+place seqtone1+place --all --jobs 7
probe replay fixed seq0+place tone0+place seqtone0+place seqssl0+place timbre habit --jobs 7 --all --deterministic
probe replay confirm seqssl1+place seqsslmix0+place seqtonemix0+place --jobs 7 --all --deterministic
probe replay second seqsslmix1+place seq1+place --jobs 7 --all --deterministic
for tag in alltones fixed confirm second; do probe report "$tag"; done
```

The first cached control took 7.27 s wall, the six-song panel 20.96 s.
All 41 plus reference interventions took 165 s. The unmodified 49-song
benchmark took 93 s. A repeated control occasionally differed by one
fingering (0.092 points on one train song). A CPU-only attempt also
differed on one song by 0.131 string-and-fret points and 0.009 Notes F.
Discarded those runs. Three repeats on each device matched on the first
affected recording. Deterministic PyTorch replay reproduced every control
score in the placement ablations. The source of the intermittent difference
is unresolved.

Real patches for 229,391 proposals took 47 s, peak 967 MiB allocated,
245 MiB on disk. Mixtures took 91 s including separation, 48 MiB stored.
Contrastive pretraining took 123 s including extraction, 83,218–108,694
patches per fold. One five-fold fit took 38–54 s with peak allocation up
to 1,369 MiB. The five-variant train comparison took 260 s. With pictures
reused, six placement ablations plus control took 126 s. These server
times include cached maps and precomputed predictions. The control runs
first and pays warmup costs. No laptop speed claim or new app dependency.
