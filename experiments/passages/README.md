# Teaching by passages

Most of the maintainer's songs have several guitars, so the [checklist](../../benchmark/admission/README.md) keeps them out. Where one of the
guitars plays alone they can still teach. This is what the first run gave, on 2026-12-26.

> **Later on 2026-12-26** the maintainer took away three of the rules used here: that the artist may have no validation or test song, that the song must
> have been drawn for train, and that a guitar needs 100 notes over all its passages. The counts below are from before that.

## All songs again, with the rules of today

The three rules are gone, and the folder has grown to 505 songs: 124 with one guitar, 381 with several. One recording could not be had.

| | Songs | Guitars | Minutes |
|---|---:|---:|---:|
| Named in the annotation, and one guitar in the tab | 290 | | 383 |
| Measured | 289 | | 378 |
| **Admitted** | **99**, by 89 artists | **111** | **99** |

73 of the 99 songs are in standard tuning, 10 open or other, 7 drop, 9 lower; 19 have a capo. The tabs have 43,734 notes in these passages.
No model has learned from the new ones yet.

What the rules turn away, one after the other, and what each does by itself. Minutes, of the 378:

| Rule | Turned away, in this order | Fail it | Would have passed but for this one |
|---|---:|---:|---:|
| Under 4 seconds, 8 notes or 3 different ones | 24.8 | | |
| Length of the recording | 57.1 | 61.2 | 15.4 |
| Pitch of the recording | 5.4 | 6.8 | 4.4 |
| The tab leaps to stay with the recording | 30.3 | 57.3 | 9.2 |
| The guitar can hardly be heard | 16.6 | 24.7 | 4.3 |
| Leaps within the passage | 11.6 | 28.9 | 1.9 |
| Too few of the notes heard, or it may be luck | 8.4 | | |
| Pieces out of time | 4.8 | 35.1 | 3.1 |
| Attacks not where the tab has them | 31.8 | 68.9 | 10.5 |
| Loud pitches that no written note explains | 29.7 | 68.9 | 18.8 |
| More pitches sound than are written | 41.0 | 117.8 | 31.8 |
| The guitar comes from several places | 17.0 | 77.3 | 17.0 |

Of the 124 songs with one guitar 91 pass the whole checklist: 3 have too little guitar, in 5 it can hardly be heard, 14 recordings have another
length, 3 another pitch, in 6 the tab leaps and 2 are out of time.

Everything below is the first run.

## What came in

438 supplied songs: 112 with one guitar, 326 with several, 1,042 passages named in the annotation. Of the songs not in the benchmark, 131
may teach by the rules on splits and artists; the others were drawn for test or validation, or share an artist with such a song.

| | Clean train songs | Passages | Together |
|---|---:|---:|---:|
| Guitars | 37 | 24, of 23 songs | 61 |
| Artists | 33 | 21 | |
| Hours | 2.20 | 0.49 | +22% |
| Notes in the tabs | 60,848 | 16,697 | +27% |
| Named chords | 2,294 | 645 | +28% |

Of 256 passages of at least 4 seconds and 8 notes (114 minutes), 65 pass by themselves (35 minutes) and 29 minutes are left once
every guitar needs 100 notes.

| | Clean train songs | Passages |
|---|---|---|
| Tuning | 23 standard, 4 lower, 1 drop, 9 open or other | 17 standard, 3 lower, 4 open or other |
| Capo | 8 of 37 | 5 of 24 |
| Frets: open, 1-4, 5-9, 10 and up | 36, 36, 17, 11% | 30, 48, 20, **2%** |
| Genre | blues 8, jazz 7, folk 6, soul 6 | folk 5, latin 5, country 3, alternative 3 |

**They lean one way:** a guitar plays alone mostly in intros and in quiet songs, so there is a lot of picking low on the neck and almost
nothing above fret 9. They won't teach the high frets, where the string listener is weakest.

## What turned the others away

Minutes, of the 114. A passage can fail several rules.

| Rule | Turned away | Would have passed but for this one |
|---|---:|---:|
| More pitches sound than are written | 29.8 | 10.3 |
| Loud pitches that no written note explains | 22.6 | 6.3 |
| Attacks not where the tab has them | 22.4 | 3.1 |
| The tab leaps to stay with the recording | 21.7 | 1.7 |
| The guitar comes from several places | 20.5 | 4.6 |
| Length of the recording | 17.0 | 5.1 |
| Pieces out of time | 7.5 | 0.4 |
| Leaps within the passage | 6.9 | 1.9 |
| Pitch of the recording | 5.7 | 3.5 |

No limit was loosened. Up to five other videos were tried for each of the 20 songs that lost 15 seconds or more to the recording: five had a better one, which gave
3 more minutes.

## What it takes to get more

Songs that were once drawn for test or validation, but failed the checklist, hold about 1.6 times as much as those that may teach. They are not
used: a song keeps its split. Only the maintainer can change that.

*Later on 2026-12-26:* he did. The split a song was drawn for before it failed no longer counts, so these may teach.

## What they gave

Everything was learned again with the 24 guitars added, with the settings and code of the [clean fit](../clean/README.md), so the chord namer still got its
60 or so updates. Same 43 songs (37 train, five-fold; 6 validation); no test songs were scored. The passages themselves are never scored.
Intervals resample the artists of the train songs.

| Metric (%) | Songs | Clean | With passages | Change | Train change, 95% interval |
|---|---:|---:|---:|---:|---:|
| Chord root | 30 | 80.8 | 82.5 | +1.7 | +1.1 to +3.2 |
| Major/minor | 30 | 58.5 | 63.7 | +5.3 | -1.3 to +5.4 |
| Sevenths | 30 | 51.8 | 56.8 | +5.0 | -1.5 to +5.7 |
| Notes someone plays | 36 | 69.6 | 68.0 | **-1.6** | -3.3 to -0.2 |
| Guitar notes found | 36 | 68.5 | 71.0 | +2.5 | -0.1 to +6.8 |
| Notes F | 36 | 67.4 | 68.2 | +0.8 | -0.5 to +3.4 |
| String | 15 | 58.5 | 56.0 | **-2.5** | -7.4 to +2.4 |
| Exact voicing | 8 | 29.8 | 29.4 | -0.4 | 0.0 to +0.3 |
| Voicing pitches | 27 | 59.5 | 61.4 | +2.0 | -2.1 to +6.8 |
| Tuning | 43 | 60.5 | 60.5 | 0.0 | -8.6 to 0.0 |
| Capo | 43 | 81.4 | 81.4 | 0.0 | none changed |
| String and fret | 36 | 47.5 | 47.6 | +0.1 | -6.4 to +5.9 |
| Exact shape, any tuning | 27 | 11.4 | 11.6 | +0.2 | 0.0 to +0.9 |

Only the root's gain is clear of chance, and so is the loss in precision. Most of the chord gain is on validation, from five songs, and most of
it is training that was too short (see the clean log). The one string score of a validation song fell by 5 points. Tuning lost one train song and won one validation song.
