# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**425 songs** by 310 artists: 169 train, 44 validation, 212 test. What they are like is read from their tabs.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 45 | 2 | 8 | 16 | 71 |
| Alternative & indie | 17 | 2 | 5 | 13 | 37 |
| Metal | 19 | 2 | 1 | 15 | 37 |
| Punk & emo | 29 | 1 | 3 | 3 | 36 |
| Pop | 12 | 1 | 8 | 4 | 25 |
| Folk & singer-songwriter | 20 | 4 | 8 | 2 | 34 |
| Country | 17 | 6 | 8 | 4 | 35 |
| Blues | 21 | 0 | 10 | 3 | 34 |
| Soul, funk & disco | 15 | 0 | 9 | 0 | 24 |
| Jazz & standards | 11 | 5 | 2 | 2 | 20 |
| Reggae & ska | 32 | 0 | 0 | 0 | 32 |
| Latin | 22 | 2 | 14 | 2 | 40 |
| **All** | 260 | 25 | 76 | 64 | 425 |

## Mode

| Mode | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| major | 218 | 51% | 89 | 24 | 105 |
| minor | 207 | 49% | 80 | 20 | 107 |

## Tonic

| Tonic | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| C | 35 | 8% | 8 | 4 | 23 |
| C# | 35 | 8% | 17 | 3 | 15 |
| D | 48 | 11% | 21 | 4 | 23 |
| D# | 41 | 10% | 12 | 4 | 25 |
| E | 44 | 10% | 18 | 3 | 23 |
| F | 22 | 5% | 7 | 4 | 11 |
| F# | 28 | 7% | 8 | 7 | 13 |
| G | 42 | 10% | 15 | 3 | 24 |
| G# | 23 | 5% | 14 | 3 | 6 |
| A | 44 | 10% | 20 | 6 | 18 |
| A# | 25 | 6% | 13 | 1 | 11 |
| B | 38 | 9% | 16 | 2 | 20 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| under 70 | 82 | 19% | 30 | 9 | 43 |
| 70-89 | 87 | 20% | 40 | 7 | 40 |
| 90-109 | 75 | 18% | 32 | 7 | 36 |
| 110-139 | 96 | 23% | 28 | 13 | 55 |
| 140 and up | 85 | 20% | 39 | 8 | 38 |

## Tuning

| Tuning | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| standard | 272 | 64% | 110 | 30 | 132 |
| half-step down | 48 | 11% | 18 | 5 | 25 |
| whole-step down | 10 | 2% | 6 | 0 | 4 |
| lower | 9 | 2% | 4 | 1 | 4 |
| drop | 44 | 10% | 12 | 5 | 27 |
| open/other | 38 | 9% | 17 | 2 | 19 |
| 7 or 8 strings | 4 | 1% | 2 | 1 | 1 |

## Capo

| Capo | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| no | 353 | 83% | 139 | 35 | 179 |
| yes | 72 | 17% | 30 | 9 | 33 |

## Released

| Released | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 16 | 4% | 7 | 1 | 8 |
| 1960s | 45 | 11% | 18 | 4 | 23 |
| 1970s | 77 | 18% | 31 | 7 | 39 |
| 1980s | 53 | 12% | 22 | 10 | 21 |
| 1990s | 64 | 15% | 22 | 6 | 36 |
| 2000s | 72 | 17% | 26 | 10 | 36 |
| 2010s | 55 | 13% | 23 | 4 | 28 |
| 2020s | 40 | 9% | 19 | 1 | 20 |
| not known | 3 | 1% | 1 | 1 | 1 |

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
