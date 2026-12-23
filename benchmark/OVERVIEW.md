# Benchmark overview

Written by `python -m benchmark overview`; don't edit it by hand.

**1200 songs** by 637 artists: 600 for tuning, 600 held out. The traits of 4 are read from the song's own files; the other 1196 are estimates.

## Genre and time signature

| Genre | 4/4 | 3/4 | 6/8, 9/8, 12/8 | odd or changing | All |
| --- | --- | --- | --- | --- | --- |
| Classic rock | 54 | 2 | 20 | 24 | 100 |
| Alternative & indie | 56 | 4 | 15 | 25 | 100 |
| Metal | 58 | 0 | 11 | 31 | 100 |
| Punk & emo | 86 | 2 | 10 | 2 | 100 |
| Pop | 65 | 3 | 29 | 4 | 101 |
| Folk & singer-songwriter | 62 | 22 | 14 | 2 | 100 |
| Country | 80 | 13 | 8 | 0 | 101 |
| Blues | 61 | 1 | 35 | 2 | 99 |
| Soul, funk & disco | 65 | 0 | 34 | 1 | 100 |
| Jazz & standards | 76 | 14 | 5 | 5 | 100 |
| Reggae & ska | 99 | 0 | 1 | 0 | 100 |
| Latin | 63 | 26 | 10 | 0 | 99 |
| **All** | 825 | 87 | 192 | 96 | 1200 |

## Mode

| Mode | Songs | Share | Held out |
| --- | --- | --- | --- |
| major | 752 | 63% | 381 |
| minor | 448 | 37% | 219 |

## Tonic

| Tonic | Songs | Share | Held out |
| --- | --- | --- | --- |
| C | 149 | 12% | 88 |
| C# | 51 | 4% | 20 |
| D | 159 | 13% | 84 |
| D# | 59 | 5% | 35 |
| E | 156 | 13% | 83 |
| F | 90 | 8% | 48 |
| F# | 57 | 5% | 18 |
| G | 130 | 11% | 60 |
| G# | 32 | 3% | 16 |
| A | 175 | 15% | 79 |
| A# | 68 | 6% | 31 |
| B | 74 | 6% | 38 |

## Tempo (BPM)

| Tempo (BPM) | Songs | Share | Held out |
| --- | --- | --- | --- |
| under 70 | 187 | 16% | 85 |
| 70-89 | 254 | 21% | 140 |
| 90-109 | 272 | 23% | 132 |
| 110-139 | 277 | 23% | 136 |
| 140 and up | 210 | 18% | 107 |

## Tuning

| Tuning | Songs | Share | Held out |
| --- | --- | --- | --- |
| standard | 1011 | 84% | 504 |
| half-step down | 38 | 3% | 18 |
| whole-step down | 13 | 1% | 7 |
| lower | 5 | 0% | 2 |
| drop | 64 | 5% | 36 |
| open/other | 64 | 5% | 31 |
| 7 or 8 strings | 5 | 0% | 2 |

## Capo

| Capo | Songs | Share | Held out |
| --- | --- | --- | --- |
| no | 1144 | 95% | 575 |
| yes | 56 | 5% | 25 |

## Released

| Released | Songs | Share | Held out |
| --- | --- | --- | --- |
| before 1960 | 63 | 5% | 30 |
| 1960s | 155 | 13% | 79 |
| 1970s | 192 | 16% | 90 |
| 1980s | 138 | 12% | 68 |
| 1990s | 172 | 14% | 85 |
| 2000s | 220 | 18% | 120 |
| 2010s | 171 | 14% | 82 |
| 2020s | 66 | 6% | 35 |
| not known | 23 | 2% | 11 |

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
