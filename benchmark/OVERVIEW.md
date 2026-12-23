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
| standard | 921 | 77% | 457 | 811 |
| half-step down | 78 | 6% | 39 | 7 |
| whole-step down | 14 | 1% | 7 | 0 |
| lower | 8 | 1% | 4 | 0 |
| drop | 94 | 8% | 51 | 20 |
| open/other | 80 | 7% | 41 | 2 |
| 7 or 8 strings | 5 | 0% | 1 | 0 |

## Capo

| Capo | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| no | 1144 | 95% | 576 | 825 |
| yes | 56 | 5% | 24 | 15 |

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

## GuitarSet, players 03-05 (90 takes of solo guitar)

|  | 0.1.0 | 0.1.1 | 0.1.2 | 0.1.3 |
| --- | --- | --- | --- | --- |
| Chord root right (% of time) | 72 | 78 | 78 | 80 |
| Major/minor right (% of time) | 75 | 82 | 82 | 84 |
| Sevenths right (% of time) | 70 | 78 | 78 | 83 |
| Key right (%) | 50 | 80 | 80 | 81 |
| Time signature right (%) |  |  | 93 | 90 |
| Tempo right (%) | 68 | 76 | 76 | 83 |
| Beats (F, %) |  |  | 76 | 82 |
| Bar lines (F, %) | 63 | 69 | 69 | 69 |
| Notes (F, %) |  |  | 75 | 93 |
| Notes on the right string (%) |  | 90 | 90 | 91 |
| Voicing exactly right (%) | 23 | 44 | 44 | 53 |
| Voicing as held right (%) | 31 | 49 | 49 | 59 |

## The 68 held-out songs of 0.1

|  | 0.1.0 | 0.1.1 | 0.1.2 | 0.1.3 |
| --- | --- | --- | --- | --- |
| Time on chords the sheet uses (%) |  |  | 94 | 97 |
| Chord changes found (F, %) |  |  | 60 | 72 |
| Sevenths vocabulary (F, %) |  |  | 73 | 76 |
| Key right (%) |  |  | 79 | 77 |
| Time signature right (%) |  |  | 97 | 95 |
| Tempo right (%) |  |  | 92 | 100 |

## The 68 tuning songs of 0.1

|  | 0.1.0 | 0.1.1 | 0.1.2 | 0.1.3 |
| --- | --- | --- | --- | --- |
| Time on chords the sheet uses (%) | 83 | 90 | 91 | 97 |
| Chord changes found (F, %) | 38 | 58 | 59 | 74 |
| Sevenths vocabulary (F, %) | 60 | 72 | 72 | 75 |
| Key right (%) | 45 | 79 | 79 | 79 |
| Time signature right (%) | 88 | 92 | 92 | 88 |
| Tempo right (%) | 69 | 75 | 75 | 88 |
