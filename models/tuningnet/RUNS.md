# What every try gave

The [whole-recording profile experiments](../../experiments/neck/README.md) use
41 admitted train songs and artist-disjoint passage lessons. The older listener
results below used a different benchmark and cannot be compared directly.

## Earlier listener

121 train songs, five-fold by artist. *Sureness* is the average logarithm of the chance given to the right tuning; the plus is the gain
over today's finder with its standard error. **Counts jump by chance**: today's finder fitted again on the same songs gets 68, not
75. So versions are compared by sureness first. 11 songs are in tunings today's finder doesn't have.

## Rules a hand must follow

Nothing below the lowest string, open strings ring, every chord playable (`rules.py`).

| On | Right |
|---|---|
| the tab's own notes | 69 |
| the notes the engine hears, more than half sure | 48 |
| the same, added to today's finder | 73 |

Even with perfect notes many tunings break no rule: typically 45 of 78 for a song in standard tuning (26 of 43 never play the low E open),
24 for one in drop. 7-13% of the notes heard lie below the lowest string.

## Clues without a network, each added to today's finder (75)

| Clue | Right | Sureness |
|---|---|---|
| chromagram, counted from the lowest string | 73 | +0.17 ± 0.07 |
| pitch histogram | 70 | +0.10 ± 0.06 |
| how long pitches ring | 69 | +0.08 ± 0.05 |
| lowest notes in the raw CQT | 72 | +0.01 ± 0.04 |
| inharmonicity, usual strings / the song's own | 75 / 75 | 0.00 / -0.01 |
| pitch drooping after the attack | 73 | -0.10 ± 0.05 |
| open strings humming on in quiet moments | 69 | -0.02 ± 0.06 |
| the body's shape in Hz (a capo doesn't move it) | 75 | -0.02 ± 0.08 |
| stiffness of the lowest notes | 69 | 0.00 ± 0.03 |

The last four were measured over today's 78 tunings, the others over 190. The droop is real but tiny: 2.3 cents in drop tuning, 1.1 in standard.

## Networks

| Try | Result |
|---|---|
| the ear: open or pressed, among notes of one pitch | 70-74% (a coin: 50) |
| its votes added up | much worse than today's finder |
| the low-note network: the guitar's low notes ranked above the others' | 82.8%, the engine 73.0% |
| today's finder told by the low-note network whose the low notes are | 65-67, as today 68 (all fitted anew) |
| judge `hears1`: 6 tunings practised, 2,500 steps | alone 58; + finder +0.05 ± 0.04 |
| judge `hears2`: 20 tunings, told what the low-note network says, 3,000 steps | alone 65; + finder 77, +0.16 ± 0.05 |
| `hears2` + chromagram, histogram, ring length, raw CQT + finder | **81, +0.24 ± 0.09** |
| judge `deaf2`: as `hears2` without the ear, 2,000 steps | alone 56; + finder 73, +0.07 ± 0.04: hearing helps |
| `hears2` + chromagram + what the low-note network hears + finder | 75, **+0.30 ± 0.08** |
| `hears2` + chromagram + ring length + finder | 79, +0.26 ± 0.07 |

With `hears2`, all clues and the finder the right tuning is first in 81 songs, in the first two in 98 and in the first three in 107 (today's
finder: first three 96). What is left are close calls, many between tunings with the same lowest string.

## Recheck on 25 December 2026

The comparison below supersedes the earlier counts. It uses the saved fold predictions, a fixed list of 190
six-string tunings, and the same regularization (`held 5`) throughout. The scale of each clue is now fitted
inside each training fold. Some earlier counts could not be reproduced exactly. The baseline for ranking
and log probability is the current finder extended to 190 candidates by `ways.finder`.

All 121 train songs and all 36 locally available validation recordings were confirmed. Each train artist
was held out in turn as part of one of five folds. For validation, the five judges' scores were averaged
and the final combination was fitted on train predictions only. No test songs were scored.

The combination in this table uses the finder, chromagram, low-note network and tuning frequencies.
“Alone” is the judge's mean score over passages without those additions. Log gains are relative to the
finder, on 116 train and 32 validation songs whose tuning is in the list. Accuracy counts all misses.

| Judge | Alone /121 | Combined /121 | Train log gain | Combined /36 | Top 3 /36 | Validation log gain |
|---|---:|---:|---:|---:|---:|---:|
| Current finder only | – | 75 | 0 | 25 | 29 | 0 |
| No judge | – | 75 | +0.180 | 25 | 29 | +0.111 |
| `deaf2`, no ear | 51 | 77 | +0.209 | 26 | 29 | +0.131 |
| `hears2`, 20 tuning patterns | 65 | 75 | +0.305 | 26 | 30 | +0.175 |
| `hard3`, practises confusions of `hears2` | 69 | 80 | +0.277 | 27 | 30 | +0.185 |
| `tabs4`, also practises on real tabs | 64 | 76 | +0.306 | 27 | 30 | +0.203 |
| `plain2`, simulated passages only, 2,000 steps | 44 | 79 | +0.364 | 27 | 30 | +0.154 |
| `plain3`, simulated passages and close calls, 3,000 steps | 52 | 79 | +0.332 | 26 | 30 | +0.148 |
| `big2`, 256 channels, 8 heads, 5 layers, 5,000 steps | 65 | 81 | +0.313 | 27 | 30 | +0.204 |

`--real 0` removes real passages from each batch. The ear, low-note network, borrowed note features
and final combination still use recordings. `--tabs` draws 35% of practice from 8,721 passages made from
real tabs. The remaining practice pool has 157,551 simulated passages. Each judge also sees the
low-note estimates, including `deaf2`.

Replacing the low-note summary with the pitch histogram, ring length and raw CQT gave `hears2`
81/121 (100 in two, 106 in three) but 24/36 on validation. Five of its six net gains on train came from
the 27 songs deliberately selected for unusual tunings. The same recipe with `plain2` reached 84/121
but 25/36 on validation. With no judge it got 26/36 but lost 3.9 points on exact standard voicings.
The same substitution for `big2` gave 81/121 and 25/36, despite the largest validation log gain (+0.248).

### What limits the result

- Three validation tunings need another six-string pattern and one needs a different string count.
  Even a perfect choice among the 190 candidates would get 32/36. On train, six targets are among
  the 112 added candidates. Neither `hard3` nor `tabs4` with the finder and low-note summary picked
  any of the 112 first. Removing the tuning frequency feature alone did not change that.
- More artists helped the final combination. Holding the networks fixed, the `hears2` histogram recipe
  got 71.5, 75.1, 77.4 and 81 right out of 121 using 25%, 50%, 75% and 100% of the eligible artists
  in each fold (16 random subsamples per fraction below 100%). This only tests the last step.
- The same recipe gave at least 90% probability to 44 train guesses and got 35 right. For `hard3`
  with the low-note summary, the corresponding figures were 20/27 on train and 10/10 on validation.
  The latter covers only 10 of 36 recordings. These scores are too uncertain to promise 90% accuracy.
- Taking the median, weighting decisive passages more, and retaining the old finder at confidence
  thresholds of 0.5 or 0.8 gave no consistent improvement over the mean on train.
- Feeding `hears2` the tab's exact notes gave 16/121 alone. That experiment also removes the ear,
  replaces the low-note evidence and changes the confidence of every note. It cannot isolate the cost
  of transcription errors.

### Effects on the finished lead sheet

The benchmark ran again with each predicted tuning supplied to the same engine, reusing results
for identical choices. The control matched the app on tuning and capo for all 36 songs.

| Validation | Tuning /36 | Capo /36 | String and fret, any tuning (32 songs) | Standard voicing (11 songs) | Notes of voicing (26 songs) |
|---|---:|---:|---:|---:|---:|
| Current finder | 25 | 29 | 58.1% | 26.2% | 62.1% |
| Five judges, `hard3`, `plain2` or `big2` | 27 | 31 | 61.7% | 26.2% | 61.8% |
| Five judges, `tabs4` | 27 | 31 | 61.5% | 26.2% | 60.0% |
| One judge trained on all train songs, `hard3` | 26 | 30 | 59.4% | 22.3% | 62.0% |
| One judge trained on all train songs, `hears2` | 27 | 31 | 61.7% | 26.2% | 61.8% |

These runs use the chromagram and low-note summary. The single judge takes the average of five
ears and five low-note models. It uses the weights fitted on out-of-fold predictions. The single
`hears2` judge gained two tunings and lost none. Standard string accuracy fell 0.4 points and
the share of voicing notes right fell 0.3. The `tabs4` loss of 2.1 points on voicing notes and the
single `hard3` loss of 3.9 on standard voicings are too large. A two-song gain on this small set
does not establish that one architecture will keep winning on new recordings.

Use the single `hears2` judge as the next comparison point. The larger five-judge model tied it on
these measures. With the histogram recipe instead, `big2` lost 3.9 points on exact standard voicings,
1.7 on correct string and fret and 1.7 on exact voicing across tunings. The app still uses the original finder.

## On the clean list, 25 December 2026, night: in the app

43 songs with bad tabs left the benchmark and 25 came, so everything was trained anew: the low-note network, the ear and the judge,
from 150 train songs (121 before, 29 of which are gone). The judge is `big2`: `--ear blindlong --size 256 5 --steps 5000 --batch 32 --real 4 --drop .15`.
With the older weights all judges gave the same on the clean songs (62 to 66 of 99), so the one that was surest of the right tuning was kept.

| | Train, five-fold (150) | Validation (42) | Right one among the first two, validation | Surer than the finder, validation |
|---|---:|---:|---:|---:|
| The finder alone | 90 | 30 | 36 | |
| + `big2`, chromagram | 97 | 32 | 36 | +0.25 |
| + `big2`, chromagram, low-note signs | **107** | 31 | 38 | **+0.28** |

The last is what `find` in `leadsheet/guitar/tuningnet.py` does. By kind, train songs: standard 66 of 75 (finder 65), capo 19 of 26 (8),
lower 14 of 23 (13), drop 6 of 12 (4), open 2 of 6 (0), tunings on no list 0 of 8. Open tunings are what is left: few songs have one.

The engine tries the judge only on the 80 tunings the rest holds likeliest; on 30 songs it chose the same as all tunings did.
