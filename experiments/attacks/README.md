# Which attacks belong to the guitar?

Train-only development against `v0.1.8` (`d72c79f`). No model or default
changed. No validation or test run. All numbers are song means in percent.
TAB precision and recall count exact (string, fret) pairs after the benchmark's
one-to-one onset and pitch match. Denominators: **all** emitted notes in
the scoring window and **all** main guitar notes respectively. TAB F is
computed per song, not from the two means. Official scores are unchanged.

## Control and error budget

Use a new private copy of the tag with its ledger, the matching 40 fold
files, checked inputs and fixed network caches, not links to the originals.
The app and listener files matched the 33-entry snapshot manifest. The ledger
has ten entries, all within the admitted pool: 41 train songs and 102 passage
guitars from 91 other recordings. No normalized artist crosses folds. The
reference run is `reach92` (development only); the script reads train rows.
The frozen [panel](panel.txt) spans five folds, sparse acoustic and dense
electric recordings, standard, lowered, drop and open tunings, including two
retuned clocks. Do not select it again by results.

```sh
export PYTHONPATH=. LEADSHEET_SUPPLEMENT=train-artists
guard() { python -m experiments.expanded.guard python -u -m "experiments.attacks.$@"; }
guard replay panel
guard replay diagnostic clean recover perfect off diagrams --all --jobs 4
```

Run tags are new output names. The first train-only private profile took
12.48 s including a counterfactual. Three workers on the six cached controls:
13.19 s wall, 3.41 s engine per recording (0.30 networks, 0.51 chooser,
2.60 other decoding), 0.15 input checks and alignment, 0.22 official scoring,
0.05 extra matching. All 41 controls and five interventions: 232 s wall,
four workers. All official control metrics reproduced exactly, including
the repeated six. No detectable replay noise here; this does not rule out
other hardware or cold-cache differences. Timings are server, not laptop.

36 tight train alignments, 27 with shapes. Five loose alignments do not
contribute note scores. The wide input supplied 5.75 proposals per written
note. Main recall fell from 86.05 raw to 83.61 hints, 74.37 chosen, 71.51
placed and 52.03 with exact fingering. 4.53% of references had a proposal
100-200 ms away but none closer, 7.79% had none within 200 ms. The remaining
raw misses include one-to-one contention. 16.54% of final matches were
over 50 ms away. Recall on same-pitch repeats within 250 ms was 61.96%.

Of emitted notes, 52.99% matched the main guitar, 16.46% only the wider
non-vocal reference, 30.54% neither; main matches absent from the wider
match were negligible. Among unmatched emissions, 3.11% were within 100 ms
of a written attack of that pitch, 23.52% an octave away, 3.10% a twelfth
above and 11.78% near a release but not an attack. Signatures overlap;
missing labels, leakage and genuine mistakes cannot be separated by the
tab alone. Don't treat every unmatched note as known noise.

| Diagnostic, not inference | Notes F | TAB R | TAB F | Shape |
|---|---:|---:|---:|---:|
| Automatic | 69.39 | 52.03 | 42.23 | 23.91 |
| Only main matches from kept notes, no extra hints | 84.31 | 56.28 | 63.80 | 32.42 |
| Match from all raw, floor confidence just above KEEP | 92.11 | 63.60 | 68.20 | 33.62 |
| Same raw matches, confidence one | 92.17 | 63.72 | 68.33 | 36.70 |
| Without string reader | 68.76 | 50.92 | 41.86 | 23.91 |
| Reader placement also used for diagrams | 69.39 | 52.03 | 42.23 | 23.99 |

The three reference interventions re-match each pool; these aren't additive
ceilings. Neither reader change helped enough. Feeding final placements
to diagrams lifted voicing pitches 66.16 to 67.50 but standard exact
voicings fell 31.68 to 31.27 (10 eligible).

## Separator screen (closed)

[Tal & Adi](https://arxiv.org/abs/2612.27220), official
[code](https://github.com/facebookresearch/DeFormer/tree/479901744958475bca09d0c1e52ae088752fb056)
and [weights](https://huggingface.co/facebook/DeFormer/tree/5e8783ca563f997dc697bc10c0241a1e42d63ee7),
both [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Noncommercial experiment only; no redistribution. The public revision was
ungated. Follow the official access terms. The paper reports 13,741 internal
training songs. No public recording/artist manifest establishes exclusions
for S. The paper's internal artist split does not establish independence
here. Nor do local folds prove exclusions for pretrained audio networks.
No external training material imported. No upload of recordings.

With the pinned checkout on `PYTHONPATH`, verify `deformer_s.pt` against
the same revision's `checksums.sha256` before loading it. SHA-256
`b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718`,
184,163,829 bytes. No need to install in the app.

```sh
guard stems /path/to/deformer_s.pt --profile
guard stems /path/to/deformer_s.pt
guard replay separation sum split blend rivals add sum-add
```

Four windows at once exhausted memory; use the official default of one.
First recording: 189.67 s audio, 50.95 s separation, 57.09 s including
model load, writing and isolated maps, then 3.10 s cached engine. Across
six: 368 s separation, peak 25,104 MiB allocated, 5.78 GB float stems,
9.2 GiB with variants. No silent/missing slots or measured lag against
the summed stems, all stereo 44.1 kHz and exact length. Sum RMS relative
to Demucs 0.91-1.13, no per-track normalization. Cached engine means
3.50 s control, 4.51 s sum with fresh string pictures. Not a cold
speed comparison: no Demucs separation repeated.

Keep Demucs no-vocals in every case. Replace only the six-source guitar,
regenerate retuned audio and both isolated maps, recompute pictures.
Split uses the maximum of independent acoustic and electric maps for
ranking, sum for tuning and strings. Blend averages waveforms. Rivals
discounts attacks stronger on combined piano, bass, keys and voice.
Add proposes additional attacks from both isolated maps. Downstream
weights frozen; no selection by song.

| Six train songs | Notes P | R | F | TAB R | TAB F | Shape |
|---|---:|---:|---:|---:|---:|---:|
| Demucs | 78.39 | 80.44 | 79.21 | 67.25 | 60.09 | 28.50 |
| S sum | 79.06 | 79.56 | 79.08 | 59.78 | 54.53 | 23.22 |
| Split | 77.78 | 80.53 | 78.91 | 60.22 | 53.88 | 22.70 |
| Blend | 78.85 | 80.44 | 79.42 | 66.88 | 60.21 | 28.25 |
| Rivals | 79.09 | 79.35 | 78.97 | 59.67 | 55.22 | 23.29 |
| Demucs add | 76.55 | 80.82 | 78.45 | 67.28 | 59.13 | 28.22 |
| S sum + add | 78.56 | 80.76 | 79.42 | 60.77 | 54.76 | 23.13 |

Sum lost one tuning (5/6 to 4/6), worst artist -43.27 TAB recall.
Blend gained 0.21 notes F but lost 0.37 TAB recall and 0.25 shape.
Stop here; no larger model. Matched six-song role fits prepared but
not used for selection. No case for an app dependency.

## Selection and placement

```sh
guard roles roles
guard replay weights roles0 main0 stroke --all --jobs 4
guard replay temporal repair stroke occupied
guard register
```

The fast three-class pilot uses only the 36 aligned whole songs, not
passages with unlabelled competing players. It predicts match outcomes
(main, other, unmatched) from fixed pitch maps. Both tree fitting and
logistic calibration exclude the outer artist fold. Each calibration
example also excludes its own fold upstream. Feature extraction took
11.71 s, fitting 34.78 s. Average the chooser with main probability plus
0.4 or 0.1 times other probability. No changes to KEEP.

| Train | Notes P | R | F | TAB P | R | F | Fret | String | Shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tagged | 69.46 | 71.51 | 69.39 | 38.47 | 52.03 | 42.23 | 70.61 | 66.57 | 23.91 |
| Roles | 69.11 | 71.01 | 69.04 | 38.16 | 52.02 | 42.13 | 71.08 | 67.16 | 23.63 |
| Main emphasis | 70.12 | 70.21 | 69.09 | 39.01 | 51.51 | 42.54 | 71.21 | 67.12 | 23.78 |
| Repeated stroke | 67.49 | 73.06 | 69.03 | 37.39 | 53.22 | 41.88 | 70.74 | 66.71 | 23.75 |

Stroke support from isolated attacks and similar bars gained TAB recall
on 27/33 artists (median +0.97, SD 1.42, range -2.22 to +4.43) and all
five folds, but lost 1.97 notes precision. Main emphasis helped TAB F
on 20 artists, not recall. On the panel, onset repair from four maps
lost 0.27 TAB recall; making a new attack pay for interrupting a held
string gained only 0.02. No change to the app.

Two train recordings with correct tuning had under 1% exact recall:
most pitches were placed one or two strings too high. A local register
prior gained 0.42 points on average but lost up to 10.92. Extra open-string
preference gained 0.48 but improved only seven songs. Adding half-second
sustain evidence directly to the tuning vote lost correct decisions.

Ideas, not imported models: [TabCNN](https://archives.ismir.net/ismir2019/paper/000033.pdf)
for joint pitch/string decisions, [Onsets and Frames](https://arxiv.org/abs/1710.11153)
for held-note evidence, [MT3](https://github.com/magenta/mt3) for instrument
identity, [NoteEM](https://arxiv.org/abs/2204.13668) for alignment uncertainty,
and [VoiceFilter](https://arxiv.org/abs/1810.04826) for competing-source
evidence. No reference signal available to the automatic engine.
