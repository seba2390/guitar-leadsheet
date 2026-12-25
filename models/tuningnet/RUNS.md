# What every try gave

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

## Not scored yet

- `hard3`: practises on the pairs that `hears2` confuses (`--hard hears2`).
- `tabs4`: the same, with a third of the practice from real tabs in altered tunings (`--tabs`, `realtabs.py`).
- Then: choose by sureness, compare on the validation songs, train on all songs, and call it from the engine.
