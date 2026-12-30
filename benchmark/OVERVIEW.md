# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**92 songs** by 80 artists: 41 train, 8 validation, 43 test. What they are like is read from their tabs.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 6 | 1 | 2 | 1 | 10 |
| Alternative & indie | 1 | 0 | 1 | 0 | 2 |
| Metal | 0 | 0 | 0 | 0 | 0 |
| Punk & emo | 4 | 1 | 0 | 0 | 5 |
| Pop | 3 | 1 | 0 | 2 | 6 |
| Folk & singer-songwriter | 10 | 2 | 3 | 0 | 15 |
| Country | 2 | 2 | 1 | 1 | 6 |
| Blues | 14 | 0 | 4 | 0 | 18 |
| Soul, funk & disco | 5 | 0 | 5 | 0 | 10 |
| Jazz & standards | 8 | 3 | 1 | 0 | 12 |
| Reggae & ska | 5 | 0 | 0 | 0 | 5 |
| Latin | 2 | 0 | 1 | 0 | 3 |
| **All** | 60 | 10 | 18 | 4 | 92 |

## Mode

| Mode | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| major | 61 | 66% | 28 | 5 | 28 |
| minor | 31 | 34% | 13 | 3 | 15 |

## Tonic

| Tonic | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| C | 10 | 11% | 4 | 0 | 6 |
| C# | 8 | 9% | 2 | 2 | 4 |
| D | 11 | 12% | 4 | 0 | 7 |
| D# | 7 | 8% | 2 | 3 | 2 |
| E | 7 | 8% | 4 | 0 | 3 |
| F | 5 | 5% | 2 | 0 | 3 |
| F# | 6 | 7% | 3 | 1 | 2 |
| G | 17 | 18% | 7 | 0 | 10 |
| G# | 2 | 2% | 2 | 0 | 0 |
| A | 9 | 10% | 4 | 1 | 4 |
| A# | 7 | 8% | 5 | 1 | 1 |
| B | 3 | 3% | 2 | 0 | 1 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| under 70 | 22 | 24% | 10 | 2 | 10 |
| 70-89 | 20 | 22% | 14 | 0 | 6 |
| 90-109 | 14 | 15% | 6 | 1 | 7 |
| 110-139 | 19 | 21% | 5 | 4 | 10 |
| 140 and up | 17 | 18% | 6 | 1 | 10 |

## Tuning

| Tuning | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| standard | 57 | 62% | 26 | 1 | 30 |
| half-step down | 10 | 11% | 3 | 6 | 1 |
| whole-step down | 1 | 1% | 0 | 0 | 1 |
| lower | 2 | 2% | 1 | 1 | 0 |
| drop | 5 | 5% | 1 | 0 | 4 |
| open/other | 17 | 18% | 10 | 0 | 7 |
| 7 or 8 strings | 0 | 0% | 0 | 0 | 0 |

## Capo

| Capo | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| no | 75 | 82% | 32 | 8 | 35 |
| yes | 17 | 18% | 9 | 0 | 8 |

## Released

| Released | Songs | Share | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| before 1960 | 8 | 9% | 4 | 0 | 4 |
| 1960s | 21 | 23% | 10 | 1 | 10 |
| 1970s | 15 | 16% | 6 | 0 | 9 |
| 1980s | 14 | 15% | 6 | 6 | 2 |
| 1990s | 6 | 7% | 1 | 0 | 5 |
| 2000s | 10 | 11% | 5 | 1 | 4 |
| 2010s | 9 | 10% | 5 | 0 | 4 |
| 2020s | 8 | 9% | 4 | 0 | 4 |
| not known | 1 | 1% | 0 | 0 | 1 |

# Scores by version

![Scores by version](progress.svg)

Percent right on the same 43 train and validation songs in `progress.txt`. Not every song qualifies for every measure. The 0.1.3 control turns off the old song-trained tempo chooser. It has enough matched notes to score string and fret on 34 songs, versus 36 for the later ones. The 0.1.7 rerun used the new checklist for scoring, but its models learned from material that later failed. These are development scores, not release tests.

|  | 0.1.3-control | 0.1.7-rerun | 0.1.8 | 0.1.9 |
| --- | --- | --- | --- | --- |
| Chord root right (% of time) | 82.1 | 82.9 | 82.6 | 82.6 |
| Major/minor right (% of time) | 77.5 | 79.5 | 77.9 | 77.9 |
| Sevenths right (% of time) | 64 | 71.3 | 70 | 70 |
| Key right (%) | 86 | 86 | 88.4 | 88.4 |
| Time signature right (%) | 79.1 | 81.4 | 81.4 | 81.4 |
| Tempo right (%) | 79.1 | 81.4 | 81.4 | 81.4 |
| Key right or related (%) | 88.4 | 89.3 | 91.6 | 91.6 |
| Tempo, or half or double it (%) | 90.7 | 90.7 | 90.7 | 90.7 |
| Notes someone plays (%) | 61.6 | 70.1 | 69.1 | 70.5 |
| Main guitar's notes found (%) | 44.6 | 69.6 | 71.6 | 72 |
| Beats (F, %) | 83.8 | 85.1 | 85.1 | 85.1 |
| Bar lines (F, %) | 73.4 | 74.2 | 74.2 | 74.2 |
| Notes (F, %) | 45.1 | 68.2 | 69.3 | 70.5 |
| Notes on the right string (%) | 54.5 | 59.7 | 62.2 | 61.5 |
| Voicing exactly right (% of time) | 8.5 | 32.3 | 29.6 | 28.7 |
| Notes of the voicing right (% of time) | 49.8 | 61.6 | 64.3 | 64.8 |
| Open strings right, as they sound (%) | 44.2 | 60.5 | 90.7 | 90.7 |
| Capo right (%) | 81.4 | 79.1 | 95.3 | 95.3 |
| Right string and fret, any tuning (%) | 29.4 | 51.8 | 68.2 | 68.2 |
| Voicing exactly right, any tuning (% of time) | 2.6 | 12.1 | 19.9 | 20.1 |

## Earlier benchmark

These scores used 91 songs, most of which later failed the checklist. Do not compare them with the chart above.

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
