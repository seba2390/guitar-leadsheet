# Learning again with more songs

## Rebuilding for the 92-song roster

Run each preparation and training command in its own fresh workspace under
`python -m experiments.expanded.guard COMMAND ...`. The guard checks the workspace
and temporary storage before starting and every five seconds. It reserves the
larger of 50 GiB and 10% of each volume, plus 30 GiB at launch and 10 GiB while running.
Run cold feature extraction and passage preparation sequentially with three
workers each. Six concurrent separations plus other inference exhausted GPU
memory in the first attempt; none of its caches were reused.

`python -m benchmark audio` now checks locally supplied recordings against
their tabs. Without confirmation the scorer would have skipped four new train
and two new validation songs. All six passed the alignment check.

Use `LEADSHEET_SUPPLEMENT=train-artists` for this fit. Of 111 admitted parts,
one shares a validation artist and eight share test artists. This leaves
102 parts from 91 songs, 194 passages (about 89 minutes), alongside 41 whole
train songs. The admission limits and the list of accepted parts are unchanged.
Rechecking SynthTab against the full roster left 21,850 of 22,388 entries.

### Before retraining

`before92`, the shipped models from cbcdb9a, 451 seconds cold. All 41 train
songs used eight held-artist models each. All eight validation songs used
the app bundle; they cover only four artists. No test scores. On the 43
previous songs the fresh run gave 60.5 tuning, 81.4 capo, 47.7 string and
fret and 56.7 string (previously 56.8). Changes from 43 to 49 songs **are
not gains**. The historical comparison below uses the earlier roster.

| % | All (n) | Train | Validation (n) | Validation SD |
|---|---:|---:|---:|---:|
| Chord root | 81.9 (36) | 81.1 | 85.5 (7) | 15.7 |
| Major/minor | 78.3 (36) | 77.8 | 80.1 (7) | 15.6 |
| Sevenths | 68.9 (36) | 69.7 | 65.7 (7) | 32.2 |
| Key | 87.8 (49) | 90.2 | 75.0 (8) | 46.3 |
| Meter | 79.6 (49) | 78.0 | 87.5 (8) | 35.4 |
| Tempo | 79.6 (49) | 80.5 | 75.0 (8) | 46.3 |
| Key or related | 90.6 (49) | 92.9 | 78.8 (8) | 40.2 |
| Tempo, half or double | 91.8 (49) | 90.2 | 100.0 (8) | 0.0 |
| Note precision | 68.2 (42) | 68.7 | 65.0 (6) | 13.8 |
| Note recall | 72.1 (42) | 71.0 | 78.3 (6) | 13.5 |
| Beats F | 84.3 (42) | 82.9 | 93.1 (6) | 8.8 |
| Bar lines F | 75.8 (42) | 74.3 | 84.7 (6) | 18.3 |
| Notes F | 68.8 (42) | 68.5 | 70.5 (6) | 11.9 |
| String | 63.0 (18) | 61.8 | 82.6 (1) | - |
| Exact voicing | 34.1 (11) | 33.2 | 43.4 (1) | - |
| Voicing pitches | 62.7 (33) | 63.2 | 60.1 (6) | 28.5 |
| Tuning | 61.2 (49) | 56.1 | 87.5 (8) | 35.4 |
| Capo | 79.6 (49) | 78.0 | 87.5 (8) | 35.4 |
| String and fret | 48.8 (42) | 48.7 | 49.2 (6) | 27.1 |
| Exact shape | 13.8 (33) | 14.5 | 11.0 (6) | 17.1 |

### Tuning controls on the shipped models

All 49 songs again, identical eligibility for each measure. `oldfinder92`
switches off the listener (`--opt tuning_ear=off`); `oldoracle92` supplies
the tab tuning and capo (`--opt tuning=tab`) only to measure headroom.

| % | Automatic | Finder alone | Given tuning and capo |
|---|---:|---:|---:|
| Tuning | 61.2 | 63.3 | 100 |
| Capo | 79.6 | 81.6 | 100 |
| String | 63.0 | 66.4 | 66.5 |
| String and fret | 48.8 | 51.1 | 75.4 |
| Voicing pitches | 62.7 | 60.1 | 56.3 |
| Exact shape | 13.8 | 13.7 | 16.0 |

Do **not** remove the listener on this evidence. The finder alone corrects
six train songs and breaks four (paired 95% artist interval for tuning:
-9.8 to +20.5 points). It loses one validation song, from 7/8 to 6/8, and
costs 2.6 points on voicing pitches overall. Supplying the truth improves
string and fret by 26.6 points, but costs 6.4 on voicing pitches. The latter
needs its own investigation; correct tuning alone will not fix diagrams.

`python -m experiments.expanded.tuning before92` uses the shipped artist
folds on the 41 train songs. It checks each automatic decision against the
benchmark. Just 38 reference tunings are among the 190 candidates; all
38 are also among the finder's 78. Standard tuning alone covers 21 songs.

| Ranking experiment | First | First two | First three |
|---|---:|---:|---:|
| Automatic | 23 | 29 | 31 |
| Finder | 25 | 28 | 31 |
| Halfway between finder and listener log scores | 25 | 29 | 31 |
| Add the log prior once more | 26 | 30 | 32 |
| Subtract half the log prior | 21 | 25 | 28 |
| Prefer recurring bass pitches with little below them | 22 | 29 | 31 |
| Prefer open pitches that sustain | 23 | 28 | 30 |
| Prefer eight common first-position shapes | 21 | 27 | 29 |

The last three add one standardized cue at a time. The intuition was that
open strings and easy positions recur (see [GAPS](https://arxiv.org/abs/2408.08653)
on classical guitar) and that repeated low notes should matter more than
isolated ones. None improved first choices. No outside recordings or
weights were used for these experiments.

**Reject the extra prior.** `--prior-tag oldprior92` adds the log prior
after shortlisting, then runs the rest of the engine unchanged. On 49 songs
tuning rose from 61.2 to 65.3, capo from 79.6 to 85.7 and string from 63.0
to 66.6. But voicing pitches fell from 62.7 to 60.7 (paired change -1.9),
note recall fell 0.8 and exact shapes did not improve. Train tuning went
from 23 to 26 of 41 (95% artist interval for the change -2.5 to +18.4
points), while validation went from 7 to 6 of 8. Validation string and fret
stayed at 49.2. This did not clear the regression check.

### Can the final tab pick the diagrams?

`python -m experiments.expanded.diagrams before92` takes the shape network's
64 candidates on the 27 eligible train songs. Instead of the voicing model
and cross-song-segment votes, add eight times the overlap with the final
transcription to the log score. Count held notes more than passing ones.
This tests whether the string listener's final placements help the diagrams.

| Train only (%) | Exact shape | Exact voicing (10 songs) | Voicing pitches |
|---|---:|---:|---:|
| Original, CPU rerun | 14.47 | 33.21 | 63.26 |
| Shape network alone | 13.95 | 31.72 | 62.84 |
| With pitch support | 13.76 | 31.83 | 63.16 |
| With string and pitch support on the same note | 14.15 | 33.03 | 62.71 |
| Mean of the two cues | 13.99 | 32.61 | 62.94 |

Drop all four: none improved even the train averages. No validation run.

### Expanded inputs and training diagnostics

The 41 whole train guitars have 67,275 notes and the 102 passage guitars
39,164. Only 5.3% of passage notes are at fret ten or higher versus 9.8%
on whole songs. The rebuilt set has 20,799 real clips from 137 lessons,
including 10,355 clips from 99 passage guitars. All 1,600 new practice
mixes together gave 163,476 clips; 38% are at fret ten or higher.

These are **not engine benchmarks**. On held-out real clips, the pitch-only
listener averaged 71.5%, the audio listener 74.8% and the equally sampled
listener 73.4%. At fret ten and above they scored 32.3%, 42.5% and 39.5%.
On 36 aligned train recordings, the tuning judge alone got 12 right; the
finder alone and the judge-score combination each got 21. This is not the
packaged tuning listener's end-to-end result.

### After retraining

`expanded92` is now the app bundle. All ten models were fitted again.
The five reader folds used 131, 132, 132, 132 and 132 usable transcriptions;
the app reader used 132 with each artist held out upstream. The run records
show the enclosing checkout `cbcdb9a`; the training and engine sources and
admission lists in the isolated fit matched `912a6a9`.

164 seconds with four workers and prepared features, not a cold timing.
Same eligibility as `before92`. Train used all 40 artist-fold files, validation
the app models. No test songs scored. Intervals are for changes in points,
resampling train artists. Validation SD is across songs, not artists.

| % | Before | Now | Train | Train change, 95% interval | Validation (n) | Validation SD |
|---|---:|---:|---:|---:|---:|---:|
| Chord root | 81.9 | 82.2 | 81.6 | -0.3 to +1.5 | 84.9 (7) | 17.8 |
| Major/minor | 78.3 | 78.9 | 78.7 | -0.6 to +2.4 | 79.7 (7) | 18.1 |
| Sevenths | 68.9 | 69.8 | 70.7 | -0.5 to +2.4 | 66.5 (7) | 32.1 |
| Key | 87.8 | 87.8 | 90.2 | unchanged | 75.0 (8) | 46.3 |
| Meter | 79.6 | 79.6 | 78.0 | unchanged | 87.5 (8) | 35.4 |
| Tempo | 79.6 | 79.6 | 80.5 | unchanged | 75.0 (8) | 46.3 |
| Key or related | 90.6 | 90.6 | 92.9 | unchanged | 78.8 (8) | 40.2 |
| Tempo, half or double | 91.8 | 91.8 | 90.2 | unchanged | 100.0 (8) | 0.0 |
| Note precision | 68.2 | 69.3 | 69.2 | -0.5 to +1.7 | 69.5 (6) | 12.1 |
| Note recall | 72.1 | 72.1 | 70.9 | -1.8 to +1.3 | 79.3 (6) | 13.2 |
| Beats F | 84.3 | 84.3 | 82.9 | unchanged | 93.1 (6) | 8.8 |
| Bar lines F | 75.8 | 75.8 | 74.3 | unchanged | 84.7 (6) | 18.3 |
| Notes F | 68.8 | 69.6 | 68.9 | -0.7 to +1.4 | 73.7 (6) | 11.4 |
| String | 63.0 | 64.4 | 63.3 | -4.9 to +9.2 | 83.4 (1) | - |
| Exact voicing | 34.1 | 32.5 | 30.7 | -6.6 to +0.4 | 50.8 (1) | - |
| Voicing pitches | 62.7 | 59.9 | 61.3 | -7.6 to +2.4 | 53.7 (6) | 21.2 |
| Tuning | 61.2 | 59.2 | 56.1 | -7.3 to +7.3 | 75.0 (8) | 46.3 |
| Capo | 79.6 | 79.6 | 75.6 | -7.7 to 0.0 | 100.0 (8) | 0.0 |
| String and fret | 48.8 | 52.2 | 50.7 | -3.7 to +8.4 | 61.4 (6) | 30.9 |
| Exact shape | 13.8 | 12.8 | 13.0 | -2.9 to -0.0 | 12.0 (6) | 19.9 |

The maintainer requested the newest fit, not a selection by score. It did
**not** pass the usual regression check: tuning, exact voicing, voicing
pitches and exact shape fell. Validation gained 12.2 points on string and
fret but lost 6.5 on voicing pitches and one correct tuning. Only four
validation artists. The low-D unit test also found weaker separation of
guitar and bass: a 0.09986 probability gap versus 0.1628 before (required
above 0.10). This artificial tone is not a measurement of song accuracy.

### Where the new tuning decisions go wrong

`python -m experiments.expanded.diagnose` in the fit workspace replays
`expanded92` and checks its choices against both saved runs. Of 20 errors,
three tunings are missing from the 190 choices. **All 46 available answers
survive the cut to 80. The other 17 errors are ranking errors.** On train,
17/21 standard tunings are right but only 6/20 others: 2/5 capo, 2/4 lower,
0/1 drop, 2/7 open, 0/3 unlisted. Six of those 14 misses are called standard.
The right answer is in the first three on 32/41 train songs.

| Stage (correct tunings) | Train, held-out artists | Validation, app |
|---|---:|---:|
| Finder alone | 25/41 | 4/8 |
| Finder + listener prior and chroma | 25/41 | 4/8 |
| Add low-note evidence | 20/41 | 6/8 |
| Add judge (actual result) | 23/41 | 6/8 |

The low-note vote fixes three train decisions but breaks eight. The judge
then fixes six and breaks three. On validation it changes **no** winner.
The net loss from the previous fit is one validation decision: neither
finder was right but the old listener corrected it and the new one did not.
Train gained one song and lost one. No individual validation analysis.

**The judge overfits, and its vote is weighted differently in the folds
and the app.** On the 33 aligned train songs with an available answer,
give all five judges the same held-out input per song, including the ear
and low-note features. Across all 190 tunings the four judges trained on
each recording get 96/132 decisions right (73%); the unseen judge gets
12/33 (36%; by fold 2/7, 1/7, 1/8, 3/5, 5/6). These are repeated decisions
on the same songs, not 132 independent songs. The seen results are for
diagnosis only. Exact tab notes without audio (`models.tuningnet.train
big2 --perfect`) give only 4/36 held out; that also changes the input
distribution and does not isolate note detection.

`models.tuningnet.save.calibration` learns each fold's blend from that
fold's own in-sample predictions on the other artists, giving the judge
weights +0.224 to +0.327. The app uses out-of-fold predictions instead:
its weight is **-0.016**. No held-out artist trained its own model, but
the folds and the app do not place the same trust in the judge.

| % | Automatic | Finder only (`finder92`) | Given tuning and capo (`oracle92`) |
|---|---:|---:|---:|
| Tuning | 59.2 | 59.2 | 100 |
| Capo | 79.6 | 81.6 | 100 |
| String | 64.4 | 68.0 | 68.0 |
| String and fret | 52.2 | 47.8 | 77.6 |
| Voicing pitches | 59.9 | 61.9 | 55.1 |
| Exact shape | 12.8 | 12.3 | 15.6 |

The whole listener fixes four tunings and breaks four. Removing it would
cost 4.4 points on string and fret. The supplied tuning is a diagnostic,
not an automatic score. No weights or scoring rules changed in this analysis.

### Recipe

Use a separate workspace for the fit, with the checked benchmark feature
directories, no historical model ledger or fitted weights, and the fixed
GuitarSet FretNet and shape counts. Keep the baseline bundle and scores apart.
After `experiments.clean.prepare.prepare_tabs` and linking the GuitarSet,
Guitar-TECHS and computed-note inputs:

```bash
export LEADSHEET_SUPPLEMENT=train-artists
guard() { python -m experiments.expanded.guard python -u -m "$@"; }
guard models.tuningnet.practice --jobs 16
guard models.stringnet.band backs --gpu
guard models.stringnet.band songs 0 1600 --gpu  # or disjoint --part I N shards
guard models.stringnet.band pack 0 1600
guard experiments.expanded.fit clips base tuning strings measure
```

The stages can be run separately. Band practice is needed only at `strings`.
`clips` rebuilds the real clips from the new separations. `measure` checks
the ledger and roster, then runs automatic tuning, finder only and the
diagnostic with the tuning supplied. Never use that last run as an app score.
The fit changes both data and passage handling: it checks guide identity,
clips sustains, restricts fingering donors and reserves the entire listening
window at passage edges. It is not a pure data ablation.

## Earlier 43-song comparison

26 December 2026. The [clean fit](../clean/README.md) (37 train songs) against the same with the [24 guitars that teach by passages](../passages/README.md), and against
that with better training. 43 songs: 37 train, five-fold by artist, and 6 validation. Test songs were not scored. **None of this went into the app.**

> **Later on 2026-12-26** the maintainer decided otherwise: **Improved** became the baseline for the 49-song run above. Some scores are lower than with the models of
> 1fe33c3, but those had learned from songs that failed the checklist.

- **Clean**: 37 songs.
- **Expanded**: and the 24 guitars. Everything else the same.
- **Improved**: expanded, the chord namer trained for 600 updates, the voicing model after it, and the string listeners with 1,597 practice songs
  (`--share songs=.45 band=.25 guitarset=.1 made=.2`): guitars with known strings over the bands of admitted train songs, never the band of an artist held out.

| Metric (%) | Songs | 0.1.7* | 1fe33c3* | Clean | Expanded | Improved | Improved - clean | Train, 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chord root | 30 | 82.9 | 82.9 | 80.8 | 82.5 | 82.0 | +1.2 | 0.0 to +3.5 |
| Major/minor | 30 | 79.5 | 79.1 | 58.5 | 63.7 | **76.9** | +18.4 | +3.7 to +31.4 |
| Sevenths | 30 | 71.3 | 71.0 | 51.8 | 56.8 | **68.9** | +17.1 | +2.7 to +30.4 |
| Key | 43 | 86.0 | 86.0 | 88.4 | 88.4 | 88.4 | 0.0 | none changed |
| Meter | 43 | 81.4 | 81.4 | 81.4 | 81.4 | 81.4 | 0.0 | none changed |
| Tempo | 43 | 81.4 | 81.4 | 81.4 | 81.4 | 81.4 | 0.0 | none changed |
| Beats F | 36 | 85.1 | 85.1 | 85.1 | 85.1 | 85.1 | 0.0 | none changed |
| Bar lines F | 36 | 74.2 | 74.2 | 74.2 | 74.2 | 74.2 | 0.0 | none changed |
| Notes someone plays | 36 | 70.1 | 69.9 | 69.6 | 68.0 | 68.0 | -1.6 | -3.4 to -0.2 |
| Guitar notes found | 36 | 69.6 | 70.4 | 68.5 | 71.0 | 70.9 | +2.4 | -0.3 to +6.7 |
| Notes F | 36 | 68.2 | 68.6 | 67.4 | 68.2 | 68.1 | +0.8 | -0.7 to +3.3 |
| String | 15 | 59.7 | 61.3 | 58.5 | 56.0 | 56.8 | -1.8 | -7.3 to +3.6 |
| Exact voicing | 8 | 32.3 | 32.3 | 29.8 | 29.4 | 29.4 | -0.5 | none changed |
| Voicing pitches | 27 | 61.6 | 61.9 | 59.5 | 61.4 | 62.5 | +3.0 | -2.0 to +9.5 |
| Tuning | 43 | 60.5 | 67.4 | 60.5 | 60.5 | 60.5 | 0.0 | -8.6 to 0.0 |
| Capo | 43 | 79.1 | 88.4 | 81.4 | 81.4 | 81.4 | 0.0 | none changed |
| String and fret | 36 | 51.8 | 56.5 | 47.5 | 47.6 | 47.7 | +0.3 | -6.0 to +6.0 |
| Exact shape, any tuning | 27 | 12.1 | 12.3 | 11.4 | 11.6 | 11.7 | +0.3 | 0.0 to +1.0 |

\* Learned from songs that did not pass the checklist, so not a fair opponent. They may flatter themselves.

## What this says

- **The chord gain is the longer training, not the passages.** With the 37 songs alone and 600 updates major/minor is 76.8, sevenths 68.6 and the root 81.7.
- **The passages gave no clear gain in the engine.** The median change per song is within a point on every score; averages move because a few songs change their
  tuning or their place on the neck. The expanded fit added 27% notes, but only 21 artists and hardly any high frets.
- **Too few songs to see small gains.** String is measured on 15 songs. Two trainings of one network move single songs by 30 points and the average by 3.
- **The app keeps its models.** The improved fit is behind 0.1.7 on major/minor (-2.6), sevenths (-2.4), string (-2.9) and string and fret (-4.0).
  *No longer so, see the note at the top.*

## Where the points are lost

- **Tuning.** Told the tuning, string and fret goes from 47.7 to **73.9** and string from 56.8 to 61.0. No training here changed that.
- **The tuning listeners** correct as many songs as they break: without them (`--opt tuning_ear=off`) six train songs are won and four lost. On the 32
  aligned songs the finder alone has 18 right, with the judge 16. The judge names all of its own songs right (100%) and 8 of 32 of others: it knows them by heart.
- **Notes.** 85.2% of the main guitar's notes are among all that is heard (32 train songs), and 71% are chosen. Six seeds, slower, larger and smaller trees, and all six
  together stay between 66.7 and 67.1 F. The precision lost to the passages is a shifted balance: at 0.32 instead of 0.28 it is 67.9 with 68.5 found, against 68.0 and 68.0 without
  the passages. So better notes need better hearing, or other clues, not more fitting.

## Tried, not kept

| Try | On artists held out | In the engine |
|---|---|---|
| Fingering network, 12,000 steps on SynthTab instead of 3,000 | mean of two rounds of three seeds 73.3 and 73.6, was 72.3 and 72.2 | string and fret +0.5, **string -3.0**, mostly two songs |
| 2,000 steps on our songs instead of 500 | 71.9 and 73.7, was 72.3 and 73.8 | - |
| Three fingering networks together | 72.5 and 73.8: no better than one | - |
| Two to four tuning networks together | 56.4 to 58.2% of 55 recordings, one alone 54.5 to 56.4 | - |
| String listeners with practice songs | reader 68.9, was 68.4 | string +0.8, string and fret +0.1 (chords and voicing changed as well) |
