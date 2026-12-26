# Which attacks belong to the guitar?

The first screens below were train-only against `v0.1.8` (`d72c79f`).
Only [following the fretting hand](#following-the-fretting-hand) went on to
validation and changed the default. No new weights or test run.
All numbers are song means in percent unless noted.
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

## Can precision pay for recovery?

```sh
guard evidence
guard roles roles --seed 1
guard replay combine joint0 joint1 --all --jobs 4
guard replay isolated add --all --jobs 4
guard replay confidence contrast open both --all --jobs 3
```

The isolated attacks of the two fixed pitch networks raised raw recall
86.05 to 90.22 but also raised proposals per reference from 5.75 to 7.92.
After selection and placement, precision fell 1.50 points, recall rose
only 0.45. Of emitted notes with isolated attack below 0.20, 25% still
matched the main guitar, 28% only the wider reference and 46% neither:
a hard veto would lose real attacks. In the more extreme case of wide
support above 0.60 and isolated below 0.12 these were 19%, 41%, 40%
on 34 songs. These are song-weighted match rates, not source labels.

`joint` uses the calibrated main model to temper the boost from similar
bars. `contrast` discounts weak isolated attacks only in proportion to
the isolated strength of the song's confident notes, and also rescues
repeated isolated attacks. `open` gives a bonus for an open string on
both placement passes proportional to how often clear notes have the
pitch of an estimated open string. Tuning itself doesn't change.

| Train | Notes P | R | F | TAB P | R | F | Fret | String | Shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tagged | 69.46 | 71.51 | 69.39 | 38.47 | 52.03 | 42.23 | 70.61 | 66.57 | 23.91 |
| Add isolated proposals | 67.96 | 71.95 | 68.70 | 37.49 | 52.59 | 41.70 | 70.91 | 66.65 | 23.54 |
| Joint seed 0 | 68.34 | 71.78 | 68.90 | 37.98 | 52.81 | 42.27 | 71.49 | 67.72 | 23.92 |
| Joint seed 1 | 68.28 | 71.86 | 68.89 | 37.82 | 52.55 | 42.09 | 71.01 | 66.74 | 23.48 |
| Contrast | 69.01 | 71.99 | 69.33 | 38.44 | 52.53 | 42.37 | 70.79 | 66.63 | 23.93 |
| Open | 69.45 | 71.42 | 69.35 | 38.88 | 52.51 | 42.66 | 71.53 | 66.62 | 24.12 |
| Both | 69.00 | 71.92 | 69.30 | 38.83 | 53.01 | 42.79 | 71.72 | 66.68 | 24.17 |

Both gained 1.66, 0.18, 0.69, 0.61, 1.83 TAB recall points by fold.
22 of 33 artists improved; median +0.42, range -1.47 to +11.95.
95% paired artist intervals: TAB recall +0.29 to +1.92, TAB F -0.04 to
+1.39, shape -0.25 to +0.91, note precision -0.81 to -0.14. Notes F
fell in four folds. Exact standard voicing rose 31.68 to 31.92, voicing
pitches 66.16 to 66.18, major/minor 78.72 to 78.73 and sevenths 70.65
to 70.66. Unchanged: root 81.60, tuning 92.68, capo 95.12, key 90.24,
meter 78.05, tempo 80.49, beat F 82.87, downbeat F 74.27. Only 17
eligible for string and 29 for chord naming. These intervals do not
correct for trying multiple rules on the same artists. None of these
results warrants changing the default. The two-seed check took 162 s
plus 46 s for the second fit; the three deterministic probes took 269 s.

## Recurring local phrases

`guard replay phrases phrase` then `guard replay local phrase balance --all --jobs 4`.
Look up six phrases by the two beats either side of an attack, skipping
its immediate neighbors. Unlike the chooser's full-bar vote, this can
match a phrase at a different bar phase. The same pitch missing in a
similar passage is evidence against an attack. `balance` averages this
and the repeated stroke probabilities, then uses the open-string bonus.

| Train | Notes P | R | F | TAB P | R | F | Fret | String | Shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tagged | 69.46 | 71.51 | 69.39 | 38.47 | 52.03 | 42.23 | 70.61 | 66.57 | 23.91 |
| Phrase | 71.32 | 70.23 | 69.48 | 39.44 | 51.02 | 42.44 | 70.31 | 66.91 | 24.21 |
| Balance | 69.29 | 71.78 | 69.32 | 38.86 | 52.85 | 42.76 | 71.67 | 66.50 | 24.16 |

On the six-song screen all six gained notes F, but the shape increase
28.50 to 30.19 came from one artist. On all train songs phrase gained
precision and lost recall in **every** fold. Balance raised TAB recall
in every fold (20/33 artists, median +0.28, range -2.94 to +13.26).
TAB F gained on 19 artists, paired 95% interval -0.13 to +1.41. Shape
gained on only two artists. Cached control/phrase/balance engine means
2.39/4.61/4.87 s, peak PyTorch allocation 693 MiB. The control alone
reuses string pictures, so this is not the inference overhead of retrieval.
No clear win on both note quality and fingering. Reserve validation for
a stronger candidate rather than choosing between these small trade-offs.

## Learning attacks, string and sustain together

`guard field` trains five small residual convolutional networks. Each
predicts match class (main, other, unmatched) at wide and isolated
proposals, with string and sustain (at least 300 ms) losses only at main
matches. The ten input channels are attack and frame maxima over 40 ms,
including both Dettato onset maps. No trained chooser predictions, tuning
decisions or reference strings as inputs. The pitch receptive field
includes fifths and octaves. Onset matching is on the original recording
clock; windows are on the retuned clock, entirely inside one admitted
interval. 136 lessons yielded 9,682 overlapping windows of 2.56 s; the
five fits used 7,661 / 7,256 / 7,953 / 7,751 / 8,107. Preparation 39 s,
600 steps per fold took 60 s total, peak 1,372 MiB allocated.

`guard replay heads rank0 neck0 field0` (56 s). Rank blends the existing
chooser with P(main) + 0.25 P(other). Field also proposes isolated attacks.
Neck changes neither: add half the predicted negative log probability for
each string before the two hand placements.

| Six train songs | Notes P | R | F | TAB R | TAB F | Shape |
|---|---:|---:|---:|---:|---:|---:|
| Tagged | 78.39 | 80.44 | 79.21 | 67.25 | 60.09 | 28.50 |
| Rank | 79.24 | 79.78 | 79.38 | 66.43 | 60.23 | 26.88 |
| Field | 77.57 | 80.39 | 78.86 | 67.12 | 59.68 | 27.10 |
| Neck | 78.41 | 80.43 | 79.22 | 67.42 | 60.27 | 28.73 |

`guard replay positions neck0 --all --jobs 4` (106 s). Standard string
rose 66.57 to 68.11, fret 70.61 to 71.60, TAB recall 52.03 to 52.60,
TAB F 42.23 to 42.66, shape 23.91 to 23.98. Notes F fell 69.39 to
69.31. Median artist TAB recall change zero (15/33 improved). The two
near-total position failures stayed under 1% exact recall. A second
opinion from the same pitch maps is not enough to resolve which string
produced a pitch. No further training or promotion of this pilot.

## Following the fretting hand

Keep the weights and tuning fixed. The reader already estimates whether an
attack belongs to the guitar, but cutting below 0.05 reduced train TAB F
from 42.23 to 41.94 and recall from 52.03 to 50.22. Giving the reader the
whole string vote instead of half gave 40.23 TAB F. Recovering weak hints
above 0.20 that agreed with a diagram gave 53.55 recall but only 41.40 TAB F.
Rewarding every diagram match instead gave 43.30 TAB F at weight 3, with one
song losing 12.75 points. Don't use the whole diagram as a fingering guide.

Instead, let a diagram support **open strings** and use the guitar stem
to locate the low edge of the part, not the lowest note of the band.
Weight each attack by chooser confidence times the stronger isolated onset
within 40 ms. For sustained chord playing, if the tenth percentile is above
the open fourth string but below the open first string, prefer positions
where the fifth string can play that bass. This is a heuristic, not a
detected capo. Sparse attacks, little isolated evidence and single-note
lines don't trigger this preference.

Compare four-fret positions in both directions through the notes, with
less cost to move during a pause. An open string can ring anywhere.
Keeping it only in first position scored slightly better overall (78.9
versus 78.7 string and fret on development), but hurt the ambiguous high
notes below. Keep the physically plausible version. Apply the resulting
string costs only to final TAB. Diagrams still use the original placement.

| 36 aligned train songs | Notes F | TAB P | TAB R | TAB F | Standard string | String and fret |
|---|---:|---:|---:|---:|---:|---:|
| 0.1.8 | 69.39 | 38.47 | 52.03 | 42.23 | 66.57 | 70.61 |
| Track only | 69.35 | 39.02 | 52.58 | 42.80 | 67.44 | 71.52 |
| Track + open strings | 69.38 | 40.16 | 53.91 | 44.03 | 67.41 | 73.67 |
| Track + bass register | 69.78 | 42.76 | 57.56 | 46.84 | 79.32 | 77.13 |
| All three | 69.81 | 43.90 | 58.89 | 48.06 | 79.29 | 79.28 |

17 eligible for standard string. String and fret gained 7.11, 0.24, 12.63,
0.36 and 22.44 points by fold. Of 33 train artists, 19 improved and six
declined. Median +0.37; artist mean +9.44 (paired bootstrap 95% interval
+2.12 to +18.65, 10,000 draws, seed 17), +3.90 without the two largest
gains. A few large corrections dominate. The interval doesn't account for
trying many alternatives. This is not evidence of a similar gain on new artists.

With correct tuning and at least 20 matched notes in the range under both
decoders, accuracy on frets 9+ rose 46.30 to 60.02 (14 songs), lower down
82.60 to 87.09 (30). The harder problem remains: when the **same pitch**
occurs at least five times each on frets 1-6 and 7-19 in a song under both
decoders, the high group barely moved (27.75 to 28.48, 31 song-pitches,
averaged within each of 12 artists then across artists).

On all 49 development recordings, same clocks and metric eligibility:
string and fret 70.9 to 78.7, notes F 70.0 to 70.4 (42 eligible), standard
string 67.5 to 79.6 (18). No change outside note and placement scores.
Validation: six eligible recordings from four artists. String and fret
72.71 to 75.07 (artist mean change +1.58, SD 1.45), precision 69.55 to
69.72, recall 79.15 to 78.87, notes F 73.73 to 73.70. Only one eligible
for standard string. No tuning or test-set conclusions.

With the same private development inputs and `reach92` control as above:

```sh
guard register
python -m benchmark.run --opt hand_position=off --tag previous
python -m benchmark.run --tag follow
python -m benchmark.compare previous follow
python -m benchmark.compare previous follow --set validation
```
