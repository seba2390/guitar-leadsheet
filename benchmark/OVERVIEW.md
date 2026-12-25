# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**81 songs** by 73 artists: 37 train, 6 validation, 38 test. What they are like is read from their tabs.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 5 | 1 | 0 | 1 | 7 |
| Alternative & indie | 1 | 0 | 1 | 0 | 2 |
| Metal | 0 | 0 | 0 | 0 | 0 |
| Punk & emo | 3 | 1 | 0 | 0 | 4 |
| Pop | 3 | 1 | 0 | 2 | 6 |
| Folk & singer-songwriter | 9 | 1 | 2 | 0 | 12 |
| Country | 2 | 2 | 1 | 1 | 6 |
| Blues | 11 | 0 | 4 | 0 | 15 |
| Soul, funk & disco | 5 | 0 | 5 | 0 | 10 |
| Jazz & standards | 7 | 3 | 1 | 0 | 11 |
| Reggae & ska | 5 | 0 | 0 | 0 | 5 |
| Latin | 2 | 0 | 1 | 0 | 3 |
| **All** | 53 | 9 | 15 | 4 | 81 |

## Mode

| Mode | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| major | 54 | 67% | 25 | 4 | 25 |
| minor | 27 | 33% | 12 | 2 | 13 |

## Tonic

| Tonic | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| C | 8 | 10% | 3 | 0 | 5 |
| C# | 7 | 9% | 2 | 2 | 3 |
| D | 10 | 12% | 3 | 0 | 7 |
| D# | 6 | 7% | 2 | 2 | 2 |
| E | 7 | 9% | 4 | 0 | 3 |
| F | 4 | 5% | 2 | 0 | 2 |
| F# | 6 | 7% | 3 | 1 | 2 |
| G | 17 | 21% | 7 | 0 | 10 |
| G# | 2 | 2% | 2 | 0 | 0 |
| A | 7 | 9% | 3 | 1 | 3 |
| A# | 6 | 7% | 5 | 0 | 1 |
| B | 1 | 1% | 1 | 0 | 0 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| under 70 | 20 | 25% | 8 | 2 | 10 |
| 70-89 | 18 | 22% | 13 | 0 | 5 |
| 90-109 | 13 | 16% | 6 | 0 | 7 |
| 110-139 | 16 | 20% | 4 | 3 | 9 |
| 140 and up | 14 | 17% | 6 | 1 | 7 |

## Tuning

| Tuning | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| standard | 51 | 63% | 23 | 1 | 27 |
| half-step down | 8 | 10% | 3 | 4 | 1 |
| whole-step down | 1 | 1% | 0 | 0 | 1 |
| lower | 2 | 2% | 1 | 1 | 0 |
| drop | 5 | 6% | 1 | 0 | 4 |
| open/other | 14 | 17% | 9 | 0 | 5 |
| 7 or 8 strings | 0 | 0% | 0 | 0 | 0 |

## Capo

| Capo | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| no | 67 | 83% | 29 | 6 | 32 |
| yes | 14 | 17% | 8 | 0 | 6 |

## Released

| Released | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 7 | 9% | 4 | 0 | 3 |
| 1960s | 18 | 22% | 9 | 1 | 8 |
| 1970s | 14 | 17% | 5 | 0 | 9 |
| 1980s | 11 | 14% | 5 | 4 | 2 |
| 1990s | 5 | 6% | 1 | 0 | 4 |
| 2000s | 10 | 12% | 5 | 1 | 4 |
| 2010s | 8 | 10% | 4 | 0 | 4 |
| 2020s | 8 | 10% | 4 | 0 | 4 |

# Scores by version

![Scores by version](progress.svg)

In percent, higher is better, on the same 91 train and validation songs up to 0.1.7, which are no longer all in the benchmark, and on the 43 of progress.txt after it. A version that isn't here scores as the one before it.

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
