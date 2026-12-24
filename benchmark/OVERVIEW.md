# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**2060 songs** by 750 artists.

- **1178 spread evenly** over genres, time signatures, keys, tempos, tunings and decades: 473 train, 119 validation, 586 test. The tables count these; their last column or row counts the rest.
- **841 extra**, mostly 4/4 in standard tuning: 525 train, 131 validation, 185 test. Scored apart from the even ones.
- The traits of 334 are read from the song's own files; the other 1726 are estimates.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 45 | 8 | 14 | 33 | 100 |
| Alternative & indie | 47 | 8 | 11 | 33 | 99 |
| Metal | 58 | 1 | 6 | 35 | 100 |
| Punk & emo | 88 | 2 | 9 | 1 | 100 |
| Pop | 24 | 6 | 59 | 4 | 93 |
| Folk & singer-songwriter | 60 | 17 | 20 | 3 | 100 |
| Country | 68 | 14 | 17 | 1 | 100 |
| Blues | 63 | 1 | 35 | 1 | 100 |
| Soul, funk & disco | 61 | 0 | 34 | 0 | 95 |
| Jazz & standards | 80 | 9 | 4 | 2 | 95 |
| Reggae & ska | 99 | 0 | 0 | 0 | 99 |
| Latin | 63 | 12 | 21 | 1 | 97 |
| **All** | 756 | 78 | 230 | 114 | 1178 |
| Extra | 770 | 2 | 52 | 17 | 841 |

## Mode

| Mode | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| major | 712 | 60% | 67 | 349 | 697 |
| minor | 466 | 40% | 52 | 237 | 144 |

## Tonic

| Tonic | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| C | 135 | 11% | 12 | 76 | 143 |
| C# | 60 | 5% | 6 | 27 | 15 |
| D | 148 | 13% | 14 | 70 | 155 |
| D# | 82 | 7% | 4 | 46 | 28 |
| E | 143 | 12% | 14 | 73 | 147 |
| F | 82 | 7% | 7 | 43 | 46 |
| F# | 68 | 6% | 9 | 30 | 7 |
| G | 121 | 10% | 13 | 58 | 115 |
| G# | 39 | 3% | 4 | 16 | 4 |
| A | 149 | 13% | 24 | 72 | 144 |
| A# | 62 | 5% | 3 | 30 | 13 |
| B | 89 | 8% | 9 | 45 | 24 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| under 70 | 223 | 19% | 24 | 104 | 70 |
| 70-89 | 235 | 20% | 23 | 137 | 193 |
| 90-109 | 238 | 20% | 27 | 118 | 233 |
| 110-139 | 271 | 23% | 26 | 127 | 244 |
| 140 and up | 211 | 18% | 19 | 100 | 101 |

## Tuning

| Tuning | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| standard | 904 | 77% | 94 | 448 | 811 |
| half-step down | 83 | 7% | 8 | 41 | 7 |
| whole-step down | 14 | 1% | 1 | 7 | 0 |
| lower | 10 | 1% | 0 | 5 | 0 |
| drop | 88 | 7% | 8 | 46 | 20 |
| open/other | 75 | 6% | 7 | 38 | 3 |
| 7 or 8 strings | 4 | 0% | 1 | 1 | 0 |

## Capo

| Capo | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| no | 1108 | 94% | 111 | 555 | 826 |
| yes | 70 | 6% | 8 | 31 | 15 |

## Released

| Released | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 60 | 5% | 8 | 27 | 22 |
| 1960s | 140 | 12% | 12 | 71 | 119 |
| 1970s | 184 | 16% | 19 | 89 | 186 |
| 1980s | 145 | 12% | 15 | 70 | 75 |
| 1990s | 176 | 15% | 17 | 86 | 136 |
| 2000s | 202 | 17% | 23 | 107 | 151 |
| 2010s | 175 | 15% | 20 | 84 | 107 |
| 2020s | 92 | 8% | 4 | 51 | 31 |
| not known | 4 | 0% | 1 | 1 | 14 |

# Scores by version

All in percent, higher is better. Scores of different sets can't be compared with each other.

## Train and validation songs of the first batch, 2026-12-23

|  | 0.1.3 |
| --- | --- |
| Chord root right (% of time) | 82.8 |
| Major/minor right (% of time) | 80.5 |
| Sevenths right (% of time) | 63.9 |
| Key right (%) | 72 |
| Time signature right (%) | 76.1 |
| Tempo right (%) | 77.6 |
| Key right or related (%) | 76.5 |
| Tempo, or half or double it (%) | 93.4 |
| Notes someone plays (%) | 56.9 |
| Main guitar's notes found (%) | 40.5 |
| Beats (F, %) | 79.5 |
| Bar lines (F, %) | 70.2 |
| Notes (F, %) | 40.4 |
| Notes on the right string (%) | 54.3 |

## Test songs of the first batch, 2026-12-23

|  | 0.1.3 |
| --- | --- |
| Chord root right (% of time) | 84.3 |
| Major/minor right (% of time) | 81.6 |
| Sevenths right (% of time) | 68.1 |
| Key right (%) | 76.8 |
| Time signature right (%) | 81.7 |
| Tempo right (%) | 74.3 |
| Key right or related (%) | 82.3 |
| Tempo, or half or double it (%) | 87.1 |
| Notes someone plays (%) | 61 |
| Main guitar's notes found (%) | 34.1 |
| Beats (F, %) | 79.4 |
| Bar lines (F, %) | 75.7 |
| Notes (F, %) | 37 |
| Notes on the right string (%) | 48.6 |
