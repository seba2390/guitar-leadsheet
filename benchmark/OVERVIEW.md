# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**2024 songs** by 732 artists.

- **1183 spread evenly** over genres, time signatures, keys, tempos, tunings and decades: 474 train, 119 validation, 590 test. The tables count these; their last column or row counts the rest.
- **841 extra**, mostly 4/4 in standard tuning: 525 train, 131 validation, 185 test. Scored apart from the even ones.
- The traits of 242 are read from the song's own files; the other 1782 are estimates.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 43 | 8 | 15 | 34 | 100 |
| Alternative & indie | 46 | 8 | 11 | 34 | 99 |
| Metal | 58 | 1 | 7 | 34 | 100 |
| Punk & emo | 88 | 2 | 9 | 1 | 100 |
| Pop | 23 | 7 | 60 | 4 | 94 |
| Folk & singer-songwriter | 60 | 17 | 20 | 3 | 100 |
| Country | 68 | 16 | 15 | 1 | 100 |
| Blues | 63 | 1 | 34 | 2 | 100 |
| Soul, funk & disco | 62 | 0 | 35 | 0 | 97 |
| Jazz & standards | 82 | 9 | 4 | 2 | 97 |
| Reggae & ska | 99 | 0 | 0 | 0 | 99 |
| Latin | 62 | 13 | 21 | 1 | 97 |
| **All** | 754 | 82 | 231 | 116 | 1183 |
| Extra | 770 | 2 | 52 | 17 | 841 |

## Mode

| Mode | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| major | 720 | 61% | 67 | 353 | 697 |
| minor | 463 | 39% | 52 | 237 | 144 |

## Tonic

| Tonic | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| C | 139 | 12% | 11 | 79 | 143 |
| C# | 60 | 5% | 6 | 27 | 15 |
| D | 148 | 13% | 14 | 69 | 155 |
| D# | 79 | 7% | 4 | 43 | 28 |
| E | 139 | 12% | 14 | 72 | 147 |
| F | 86 | 7% | 7 | 45 | 46 |
| F# | 67 | 6% | 9 | 31 | 7 |
| G | 125 | 11% | 14 | 59 | 115 |
| G# | 37 | 3% | 4 | 16 | 4 |
| A | 149 | 13% | 24 | 72 | 144 |
| A# | 62 | 5% | 3 | 30 | 13 |
| B | 92 | 8% | 9 | 47 | 24 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| under 70 | 221 | 19% | 24 | 101 | 70 |
| 70-89 | 237 | 20% | 23 | 140 | 193 |
| 90-109 | 239 | 20% | 26 | 118 | 233 |
| 110-139 | 273 | 23% | 27 | 128 | 244 |
| 140 and up | 213 | 18% | 19 | 103 | 101 |

## Tuning

| Tuning | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| standard | 909 | 77% | 94 | 452 | 811 |
| half-step down | 79 | 7% | 8 | 38 | 7 |
| whole-step down | 14 | 1% | 1 | 7 | 0 |
| lower | 9 | 1% | 0 | 5 | 0 |
| drop | 90 | 8% | 8 | 47 | 20 |
| open/other | 78 | 7% | 7 | 40 | 3 |
| 7 or 8 strings | 4 | 0% | 1 | 1 | 0 |

## Capo

| Capo | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| no | 1116 | 94% | 110 | 561 | 826 |
| yes | 67 | 6% | 9 | 29 | 15 |

## Released

| Released | Songs | Share | Validation | Test | Extra |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 60 | 5% | 8 | 27 | 22 |
| 1960s | 142 | 12% | 12 | 73 | 119 |
| 1970s | 185 | 16% | 19 | 90 | 186 |
| 1980s | 145 | 12% | 15 | 70 | 75 |
| 1990s | 176 | 15% | 17 | 86 | 136 |
| 2000s | 202 | 17% | 23 | 107 | 151 |
| 2010s | 177 | 15% | 20 | 85 | 107 |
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
