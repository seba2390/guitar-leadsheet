# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**76 songs** by 70 artists: 33 train, 6 validation, 37 test. What they are like is read from their tabs.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 5 | 0 | 0 | 1 | 6 |
| Alternative & indie | 1 | 0 | 1 | 0 | 2 |
| Metal | 0 | 0 | 0 | 0 | 0 |
| Punk & emo | 3 | 1 | 0 | 0 | 4 |
| Pop | 3 | 1 | 0 | 2 | 6 |
| Folk & singer-songwriter | 8 | 1 | 2 | 0 | 11 |
| Country | 2 | 2 | 1 | 1 | 6 |
| Blues | 11 | 0 | 4 | 0 | 15 |
| Soul, funk & disco | 4 | 0 | 4 | 0 | 8 |
| Jazz & standards | 6 | 3 | 1 | 0 | 10 |
| Reggae & ska | 5 | 0 | 0 | 0 | 5 |
| Latin | 2 | 0 | 1 | 0 | 3 |
| **All** | 50 | 8 | 14 | 4 | 76 |

## Mode

| Mode | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| major | 51 | 67% | 22 | 4 | 25 |
| minor | 25 | 33% | 11 | 2 | 12 |

## Tonic

| Tonic | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| C | 7 | 9% | 3 | 0 | 4 |
| C# | 7 | 9% | 2 | 2 | 3 |
| D | 9 | 12% | 2 | 0 | 7 |
| D# | 6 | 8% | 2 | 2 | 2 |
| E | 7 | 9% | 4 | 0 | 3 |
| F | 4 | 5% | 2 | 0 | 2 |
| F# | 5 | 7% | 2 | 1 | 2 |
| G | 16 | 21% | 7 | 0 | 9 |
| G# | 1 | 1% | 1 | 0 | 0 |
| A | 7 | 9% | 3 | 1 | 3 |
| A# | 6 | 8% | 5 | 0 | 1 |
| B | 1 | 1% | 0 | 0 | 1 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| under 70 | 19 | 25% | 8 | 2 | 9 |
| 70-89 | 16 | 21% | 12 | 0 | 4 |
| 90-109 | 13 | 17% | 5 | 0 | 8 |
| 110-139 | 14 | 18% | 2 | 3 | 9 |
| 140 and up | 14 | 18% | 6 | 1 | 7 |

## Tuning

| Tuning | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| standard | 47 | 62% | 20 | 1 | 26 |
| half-step down | 8 | 11% | 3 | 4 | 1 |
| whole-step down | 1 | 1% | 0 | 0 | 1 |
| lower | 2 | 3% | 1 | 1 | 0 |
| drop | 5 | 7% | 1 | 0 | 4 |
| open/other | 13 | 17% | 8 | 0 | 5 |
| 7 or 8 strings | 0 | 0% | 0 | 0 | 0 |

## Capo

| Capo | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| no | 63 | 83% | 26 | 6 | 31 |
| yes | 13 | 17% | 7 | 0 | 6 |

## Released

| Released | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 7 | 9% | 4 | 0 | 3 |
| 1960s | 17 | 22% | 9 | 1 | 7 |
| 1970s | 14 | 18% | 5 | 0 | 9 |
| 1980s | 10 | 13% | 4 | 4 | 2 |
| 1990s | 5 | 7% | 1 | 0 | 4 |
| 2000s | 10 | 13% | 5 | 1 | 4 |
| 2010s | 7 | 9% | 3 | 0 | 4 |
| 2020s | 6 | 8% | 2 | 0 | 4 |

# Scores by version

![Scores by version](progress.svg)

In percent, higher is better, on the same 91 train and validation songs up to 0.1.7, which are no longer all in the benchmark, and on the 39 of progress.txt after it. A version that isn't here scores as the one before it.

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
