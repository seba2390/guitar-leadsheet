# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**2040 songs** by 737 artists.

- **1200 spread evenly** over genres, time signatures, keys, tempos, tunings and decades: 600 for tuning, 600 held out. The tables count these; their last column or row counts the rest.
- **840 extra**, mostly 4/4 in standard tuning: 655 for tuning, 185 held out. Scored apart from the even ones.
- The traits of 152 are read from the song's own files; the other 1888 are estimates.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 41 | 8 | 15 | 36 | 100 |
| Alternative & indie | 46 | 8 | 12 | 34 | 100 |
| Metal | 57 | 0 | 8 | 35 | 100 |
| Punk & emo | 87 | 2 | 9 | 2 | 100 |
| Pop | 23 | 10 | 61 | 6 | 100 |
| Folk & singer-songwriter | 60 | 20 | 18 | 2 | 100 |
| Country | 67 | 18 | 14 | 1 | 100 |
| Blues | 63 | 1 | 34 | 2 | 100 |
| Soul, funk & disco | 60 | 0 | 40 | 0 | 100 |
| Jazz & standards | 80 | 11 | 5 | 4 | 100 |
| Reggae & ska | 100 | 0 | 0 | 0 | 100 |
| Latin | 63 | 18 | 18 | 1 | 100 |
| **All** | 747 | 96 | 234 | 123 | 1200 |
| Extra | 770 | 1 | 52 | 17 | 840 |

## Mode

| Mode | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| major | 735 | 61% | 363 | 696 |
| minor | 465 | 39% | 237 | 144 |

## Tonic

| Tonic | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| C | 143 | 12% | 80 | 142 |
| C# | 61 | 5% | 30 | 15 |
| D | 150 | 12% | 72 | 155 |
| D# | 78 | 6% | 41 | 28 |
| E | 144 | 12% | 76 | 147 |
| F | 89 | 7% | 50 | 46 |
| F# | 65 | 5% | 26 | 7 |
| G | 125 | 10% | 58 | 115 |
| G# | 40 | 3% | 19 | 4 |
| A | 151 | 13% | 71 | 144 |
| A# | 66 | 6% | 32 | 13 |
| B | 88 | 7% | 45 | 24 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| under 70 | 222 | 18% | 103 | 70 |
| 70-89 | 242 | 20% | 141 | 193 |
| 90-109 | 248 | 21% | 122 | 232 |
| 110-139 | 277 | 23% | 132 | 244 |
| 140 and up | 211 | 18% | 102 | 101 |

## Tuning

| Tuning | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| standard | 920 | 77% | 457 | 810 |
| half-step down | 79 | 7% | 39 | 7 |
| whole-step down | 14 | 1% | 7 | 0 |
| lower | 8 | 1% | 4 | 0 |
| drop | 94 | 8% | 51 | 20 |
| open/other | 80 | 7% | 41 | 3 |
| 7 or 8 strings | 5 | 0% | 1 | 0 |

## Capo

| Capo | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| no | 1142 | 95% | 575 | 825 |
| yes | 58 | 5% | 25 | 15 |

## Released

| Released | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| before 1960 | 61 | 5% | 27 | 22 |
| 1960s | 144 | 12% | 74 | 119 |
| 1970s | 185 | 15% | 90 | 186 |
| 1980s | 148 | 12% | 73 | 75 |
| 1990s | 177 | 15% | 87 | 136 |
| 2000s | 205 | 17% | 108 | 151 |
| 2010s | 179 | 15% | 85 | 107 |
| 2020s | 97 | 8% | 55 | 31 |
| not known | 4 | 0% | 1 | 13 |

# Scores by version

All in percent, higher is better. Scores of different sets can't be compared with each other.

## Tuning songs of the first batch, 2026-12-23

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

## Held-out songs of the first batch, 2026-12-23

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
