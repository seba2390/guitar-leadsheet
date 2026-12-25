# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**443 songs** by 317 artists: 191 train, 51 validation, 201 test. What they are like is read from their tabs.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 45 | 2 | 8 | 15 | 70 |
| Alternative & indie | 14 | 2 | 5 | 12 | 33 |
| Metal | 43 | 1 | 2 | 15 | 61 |
| Punk & emo | 27 | 1 | 3 | 3 | 34 |
| Pop | 10 | 1 | 8 | 4 | 23 |
| Folk & singer-songwriter | 31 | 5 | 7 | 2 | 45 |
| Country | 16 | 5 | 8 | 4 | 33 |
| Blues | 19 | 0 | 10 | 3 | 32 |
| Soul, funk & disco | 14 | 0 | 9 | 0 | 23 |
| Jazz & standards | 11 | 5 | 2 | 2 | 20 |
| Reggae & ska | 30 | 0 | 0 | 0 | 30 |
| Latin | 22 | 2 | 13 | 2 | 39 |
| **All** | 282 | 24 | 75 | 62 | 443 |

## Mode

| Mode | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| major | 231 | 52% | 105 | 29 | 97 |
| minor | 212 | 48% | 86 | 22 | 104 |

## Tonic

| Tonic | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| C | 40 | 9% | 13 | 6 | 21 |
| C# | 35 | 8% | 17 | 3 | 15 |
| D | 54 | 12% | 27 | 5 | 22 |
| D# | 40 | 9% | 11 | 4 | 25 |
| E | 45 | 10% | 19 | 3 | 23 |
| F | 25 | 6% | 9 | 5 | 11 |
| F# | 26 | 6% | 7 | 7 | 12 |
| G | 46 | 10% | 20 | 3 | 23 |
| G# | 23 | 5% | 15 | 3 | 5 |
| A | 43 | 10% | 20 | 6 | 17 |
| A# | 27 | 6% | 15 | 2 | 10 |
| B | 39 | 9% | 18 | 4 | 17 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| under 70 | 81 | 18% | 29 | 10 | 42 |
| 70-89 | 89 | 20% | 44 | 7 | 38 |
| 90-109 | 75 | 17% | 35 | 7 | 33 |
| 110-139 | 95 | 21% | 29 | 13 | 53 |
| 140 and up | 103 | 23% | 54 | 14 | 35 |

## Tuning

| Tuning | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| standard | 260 | 59% | 102 | 30 | 128 |
| half-step down | 46 | 10% | 17 | 5 | 24 |
| whole-step down | 9 | 2% | 5 | 0 | 4 |
| lower | 8 | 2% | 4 | 1 | 3 |
| drop | 70 | 16% | 36 | 10 | 24 |
| open/other | 46 | 10% | 25 | 4 | 17 |
| 7 or 8 strings | 4 | 1% | 2 | 1 | 1 |

## Capo

| Capo | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| no | 371 | 84% | 161 | 41 | 169 |
| yes | 72 | 16% | 30 | 10 | 32 |

## Released

| Released | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 15 | 3% | 6 | 1 | 8 |
| 1960s | 44 | 10% | 17 | 4 | 23 |
| 1970s | 71 | 16% | 27 | 7 | 37 |
| 1980s | 52 | 12% | 21 | 10 | 21 |
| 1990s | 60 | 14% | 20 | 6 | 34 |
| 2000s | 82 | 19% | 38 | 14 | 30 |
| 2010s | 66 | 15% | 33 | 5 | 28 |
| 2020s | 48 | 11% | 26 | 3 | 19 |
| not known | 5 | 1% | 3 | 1 | 1 |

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
