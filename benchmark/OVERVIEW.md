# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**2055 songs** by 749 artists.

- **1173 spread evenly** over genres, time signatures, keys, tempos, tunings and decades: 472 train, 117 validation, 584 test. The tables count these; their last column or row counts the rest.
- **841 extra**, mostly 4/4 in standard tuning: 525 train, 131 validation, 185 test. Scored apart from the even ones.
- The traits of 443 are read from the song's own files; the other 1612 are estimates.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 45 | 8 | 14 | 33 | 100 |
| Alternative & indie | 47 | 8 | 11 | 33 | 99 |
| Metal | 57 | 1 | 6 | 36 | 100 |
| Punk & emo | 88 | 1 | 8 | 3 | 100 |
| Pop | 25 | 4 | 58 | 5 | 92 |
| Folk & singer-songwriter | 60 | 15 | 21 | 3 | 99 |
| Country | 71 | 9 | 16 | 4 | 100 |
| Blues | 62 | 1 | 34 | 3 | 100 |
| Soul, funk & disco | 63 | 0 | 32 | 0 | 95 |
| Jazz & standards | 80 | 7 | 3 | 2 | 92 |
| Reggae & ska | 99 | 0 | 0 | 0 | 99 |
| Latin | 63 | 12 | 20 | 2 | 97 |
| **All** | 760 | 66 | 223 | 124 | 1173 |
| Extra | 770 | 2 | 52 | 17 | 841 |

## Mode

| Mode | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| major | 705 | 60% | 65 | 341 | 697 |
| minor | 468 | 40% | 52 | 243 | 144 |

## Tonic

| Tonic | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| C | 132 | 11% | 13 | 74 | 143 |
| C# | 62 | 5% | 6 | 27 | 15 |
| D | 144 | 12% | 10 | 71 | 155 |
| D# | 87 | 7% | 5 | 50 | 28 |
| E | 143 | 12% | 14 | 75 | 147 |
| F | 81 | 7% | 8 | 42 | 46 |
| F# | 63 | 5% | 9 | 28 | 7 |
| G | 120 | 10% | 11 | 58 | 115 |
| G# | 42 | 4% | 5 | 16 | 4 |
| A | 149 | 13% | 24 | 69 | 144 |
| A# | 63 | 5% | 3 | 29 | 13 |
| B | 87 | 7% | 9 | 45 | 24 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| under 70 | 217 | 18% | 24 | 103 | 70 |
| 70-89 | 240 | 20% | 20 | 136 | 193 |
| 90-109 | 227 | 19% | 24 | 114 | 233 |
| 110-139 | 273 | 23% | 29 | 129 | 244 |
| 140 and up | 216 | 18% | 20 | 102 | 101 |

## Tuning

| Tuning | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| standard | 897 | 76% | 92 | 443 | 811 |
| half-step down | 84 | 7% | 8 | 41 | 7 |
| whole-step down | 15 | 1% | 1 | 7 | 0 |
| lower | 11 | 1% | 1 | 5 | 0 |
| drop | 88 | 8% | 8 | 49 | 20 |
| open/other | 74 | 6% | 6 | 38 | 3 |
| 7 or 8 strings | 4 | 0% | 1 | 1 | 0 |

## Capo

| Capo | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| no | 1092 | 93% | 108 | 545 | 826 |
| yes | 81 | 7% | 9 | 39 | 15 |

## Released

| Released | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 60 | 5% | 8 | 27 | 22 |
| 1960s | 139 | 12% | 11 | 71 | 119 |
| 1970s | 183 | 16% | 19 | 88 | 186 |
| 1980s | 144 | 12% | 15 | 69 | 75 |
| 1990s | 176 | 15% | 17 | 86 | 136 |
| 2000s | 202 | 17% | 23 | 107 | 151 |
| 2010s | 173 | 15% | 19 | 84 | 107 |
| 2020s | 92 | 8% | 4 | 51 | 31 |
| not known | 4 | 0% | 1 | 1 | 14 |

# Scores by version

![Scores by version](progress.svg)

In percent, higher is better, always on the same 91 train and validation songs. A version that isn't here scores as the one before it.

|  | 0.1.3 | 0.1.4 | 0.1.7 |
| --- | --- | --- | --- |
| Chord root right (% of time) | 83 | 84.4 | 84.4 |
| Major/minor right (% of time) | 81 | 83.5 | 83.5 |
| Sevenths right (% of time) | 64 | 71.4 | 71.4 |
| Key right (%) | 74 | 78.9 | 78.9 |
| Time signature right (%) | 78 | 92.7 | 92.7 |
| Tempo right (%) | 77 | 87.9 | 87.9 |
| Key right or related (%) |  | 81.4 | 81.4 |
| Tempo, or half or double it (%) |  | 97.8 | 97.8 |
| Notes someone plays (%) |  | 65.5 | 68.5 |
| Main guitar's notes found (%) |  | 64.6 | 66.7 |
| Beats (F, %) | 80 | 84.4 | 84.4 |
| Bar lines (F, %) | 72 | 76.2 | 76.2 |
| Notes (F, %) | 40 | 63.2 | 65.6 |
| Notes on the right string (%) | 54 | 63.6 | 66 |
| Voicing exactly right (% of time) | 8 | 23.2 | 23.2 |
| Notes of the voicing right (% of time) |  | 59.4 | 60.6 |
| Open strings right, as they sound (%) | 47 | 56 | 69.2 |
| Capo right (%) | 80 | 80.2 | 86.8 |
| Right string and fret, any tuning (%) | 32 | 47 | 56.4 |
| Voicing exactly right, any tuning (% of time) |  | 14.7 | 16.4 |
