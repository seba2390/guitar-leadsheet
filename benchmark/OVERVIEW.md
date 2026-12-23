# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**2039 songs** by 737 artists.

- **1200 spread evenly** over genres, time signatures, keys, tempos, tunings and decades: 600 for tuning, 600 held out. The tables count these; their last column or row counts the rest.
- **839 extra**, mostly 4/4 in standard tuning: 654 for tuning, 185 held out. Scored apart from the even ones.
- The traits of 3 are read from the song's own files; the other 2036 are estimates.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 38 | 8 | 15 | 39 | 100 |
| Alternative & indie | 46 | 8 | 12 | 34 | 100 |
| Metal | 55 | 0 | 9 | 36 | 100 |
| Punk & emo | 86 | 2 | 10 | 2 | 100 |
| Pop | 22 | 11 | 62 | 5 | 100 |
| Folk & singer-songwriter | 60 | 22 | 16 | 2 | 100 |
| Country | 66 | 18 | 16 | 0 | 100 |
| Blues | 64 | 1 | 33 | 2 | 100 |
| Soul, funk & disco | 59 | 0 | 40 | 1 | 100 |
| Jazz & standards | 80 | 12 | 4 | 4 | 100 |
| Reggae & ska | 99 | 0 | 1 | 0 | 100 |
| Latin | 63 | 26 | 11 | 0 | 100 |
| **All** | 738 | 108 | 229 | 125 | 1200 |
| Extra | 770 | 1 | 52 | 16 | 839 |

## Mode

| Mode | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| major | 739 | 62% | 365 | 697 |
| minor | 461 | 38% | 235 | 142 |

## Tonic

| Tonic | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| C | 144 | 12% | 82 | 143 |
| C# | 56 | 5% | 27 | 14 |
| D | 148 | 12% | 73 | 157 |
| D# | 77 | 6% | 42 | 26 |
| E | 141 | 12% | 75 | 149 |
| F | 89 | 7% | 48 | 46 |
| F# | 61 | 5% | 23 | 7 |
| G | 128 | 11% | 58 | 112 |
| G# | 40 | 3% | 19 | 4 |
| A | 160 | 13% | 74 | 145 |
| A# | 67 | 6% | 33 | 14 |
| B | 89 | 7% | 46 | 22 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| under 70 | 218 | 18% | 103 | 73 |
| 70-89 | 242 | 20% | 139 | 188 |
| 90-109 | 253 | 21% | 125 | 231 |
| 110-139 | 278 | 23% | 131 | 246 |
| 140 and up | 209 | 17% | 102 | 101 |

## Tuning

| Tuning | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| standard | 916 | 76% | 452 | 813 |
| half-step down | 78 | 6% | 40 | 6 |
| whole-step down | 14 | 1% | 7 | 0 |
| lower | 9 | 1% | 5 | 0 |
| drop | 94 | 8% | 51 | 18 |
| open/other | 84 | 7% | 44 | 2 |
| 7 or 8 strings | 5 | 0% | 1 | 0 |

## Capo

| Capo | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| no | 1150 | 96% | 579 | 827 |
| yes | 50 | 4% | 21 | 12 |

## Released

| Released | Songs | Share | Held out | Extra |
| --- | --- | --- | --- | --- |
| before 1960 | 61 | 5% | 27 | 22 |
| 1960s | 144 | 12% | 74 | 119 |
| 1970s | 185 | 15% | 90 | 185 |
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
