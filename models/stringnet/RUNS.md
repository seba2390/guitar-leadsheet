# Runs

Right string, in percent, of artists the network never heard. `runs.csv` has every run made with `train.py`; the tables here say
what they taught us. "Clips" are the clear notes cut from 100 train songs, "whole songs" all notes of the main guitar of the same
songs, as the tab has them, through the engine's own placing. For whole songs the share between the network and the engine was
picked on the same songs, so those numbers are a little flattering.

**26 December 2026: the networks were learned again**, only from songs and passages that passed the [checklist](../../benchmark/admission/README.md).
`first` and `habit` are shared by both fits. The weights of `today`, `g48-5k`, `passage-pilot` and `pilot-band` are removed.
Everything below is about the earlier networks, unless it says otherwise. In `runs.csv` the earlier runs of the same names are called
`fast48-before` and `even-before` (100 songs), `fast48-69`, `even-69` and `habit-69` (69 songs), and `fast48-57`, `even-57` and `habit-57` (57 lessons).

| New run, clips | All | Frets 0-4 | 5-7 | 8-9 | 10+ | One note alone |
|---|---|---|---|---|---|---|
| `fast48` | 74.8 | 83.6 | 70.7 | 61.9 | 42.5 | 72.3 |
| `even` | 73.4 | 82.2 | 65.7 | 61.5 | 39.5 | 70.1 |
| `cleanfast` | 74.1 | 83.9 | 69.2 | 60.0 | 37.8 | 68.0 |
| `cleaneven` | 73.7 | 81.6 | 67.9 | 58.7 | 43.0 | 71.1 |
| `habit`, only the pitch | 71.5 | 82.2 | 67.1 | 55.7 | 32.3 | 59.5 |

These are of the clips of 137 songs and guitars, so they don't compare with the tables below. What they gave in the engine is in
[experiments/expanded](../../experiments/expanded/README.md) and [experiments/neck](../../experiments/neck/README.md).
Leaving out the older band practice cost `cleanfast` 0.7 points versus `fast48`
but `cleaneven` gained 0.3 versus `even`. The `commit` in the generated records
is the enclosing checkout, not the source snapshot; the profile and reader
preparation code is in `97342c0`.

## Whole songs

| Date | What | Right string | Songs up / down | The 20 songs under 70% |
|---|---|---|---|---|
| 24 Dec 2026 | The engine alone, version 0.1.6 and later | 81.6 | | 53.4 |
| 25 Dec | First network (up to three notes at once), weighed half and half | 83.5 | 50 / 13 | 60.0 |
| 25 Dec | Both networks averaged | 84.0 | 50 / 24 | 63.6 |
| 25 Dec | + the stretch of the overtones measured on its own | 84.3 | | |
| 25 Dec | + what a note's repeats in the song say | 84.5 | 54 / 23 | 66.1 |
| 25 Dec | + the network trained evenly (`even`) | **84.7** | 52 / 20 | 66.7 |
| 25 Dec | The same two networks, weighed by this module (`whole.py`) | 84.3 | 53 / 19 | 64.7 |
| 25 Dec | `repeat25`, same pair at 0.7 on the new setup | 84.25 | 55 / 20 | 64.2 |
| 25 Dec | `gridshort`, `g48-5k` and `even` at 0.7 | 84.49 | 51 / 25 | 65.1 |
| 25 Dec | `fast48` and `even` | 84.80 | 54 / 20 | 66.4 |
| 25 Dec | + extra evidence (`fast-evidence`) | 84.89 | 53 / 24 | 67.5 |
| 25 Dec | `mix4k` (3,990 practice songs) for `fast48` | 84.57 | 50 / 24 | 65.8 |
| 25 Dec | the same drawn evenly (`mix4keven`) with `fast48` | 84.56 | 52 / 21 | 65.0 |
| 25 Dec | `mix4k` and `mix4keven` | 84.55 | 52 / 19 | 65.1 |
| 25 Dec | `fast48`, `even` and the 32-note passage with 3,990 practice songs | 83.99 | 49 / 24 | 64.9 |
| 25 Dec | **the reader** alone (`reader.py`) | 85.22 | 59 / 25 | 67.6 |
| 25 Dec | **the reader** and `fast-evidence`, half and half | **86.56** | 66 / 14 | 68.1 |
| 25 Dec | reader `lent`: blurred loans, 3,000 steps and 1,000 of our own | 85.32 | 61 / 22 | 65.9 |
| 25 Dec | reader `lentmore`: the practice songs lend too | 85.67 | 65 / 17 | 66.7 |
| 25 Dec | reader `ears4`: four listeners (`fast48`, `even`, `mix4k`, `mix4keven`), at 0.5 | **85.87** | 64 / 13 | 67.2 |
| 25 Dec | `ears4`, `lentmore` and `fast-evidence`, at 1 | **86.76** | 65 / 16 | 71.4 |

For `gridshort` against `repeat25`, 32 songs gained more than half a point and 26 lost that much.
The gain of 0.24 points is uncertain. Resampling the 75 artists as groups 10,000 times gave a 95%
interval of −0.28 to +0.74 points. After placement the scores at open, 1–4, 5–7, 8–9 and 10+ were
93.16, 86.57, 76.51, 74.96 and 52.45, counting songs with at least 15 notes in each range.

The rows above the first `whole.py` result were weighed by the scripts in `experiments/string_sound`. New runs are compared with the **84.3** of `whole.py`.
Telling the weighing how unsure each network is over the whole song cost about half a point, so it no longer gets that.

By place on the neck, before the placing: open to fret 7 85.0, frets 8 to 9 72.2, **fret 10 and up 50.7**. That is where the rest is lost.

## Clips

| Run | All | Frets 0-4 | 5-7 | 8-9 | 10+ | One note alone | What it taught us |
|---|---|---|---|---|---|---|---|
| `today` | 75.3 | 82.3 | 74.2 | 60.3 | 46.3 | 74.3 | The network everything is compared with |
| `even` | 72.9 | 81.8 | 63.4 | 57.3 | 53.9 | 73.0 | Without habits it hears the high frets better and frets 5 to 7 worse. A good second opinion |
| inputs prepared (stretch, colour, repeats laid open) | 75.0 | 82.1 | 74.0 | 59.5 | 45.3 | 77.2 | Better for single notes only |
| both | 74.1 | 82.8 | 64.5 | 57.4 | 53.5 | 76.2 | The two gains don't add up |
| no songs at all, only GuitarSet and made-up notes | 64.0 | | | | | | Worse than guessing from the pitch (66.8): clean recordings don't carry over to a separated band |
| `today15`: `today` with 15 new songs, 7,900 clips | 75.5 | 83.3 | 74.6 | 59.8 | 45.7 | 74.7 | 0.2 more: too few songs to tell |
| `g48-5k` | 75.7 | 82.2 | 75.0 | 61.7 | 47.4 | 75.5 | Batch 512 from scratch, 5,000 steps. A small gain over today15 except at frets 0–4 |
| `pilot-band`: no songs, but 45 practice songs over real bands | 63.2 | 68.7 | 60.5 | 53.2 | 47.3 | 63.8 | Practice songs carry over: fret 10 and up from 35.4 to 47.3 without one real song. Low frets lose, as 42% of the practice notes are high ones |
| `all` | 75.3 | 82.7 | 73.6 | 59.6 | 46.1 | 75.9 | 108 practice songs mixed with the real ones. No overall gain |
| `allevenly` | 72.9 | 81.8 | 62.5 | 56.7 | 54.5 | 70.3 | Same overall as even. Above fret 9 up 0.6, single notes down 2.7 |
| only from the pitch | 66.8 | | | | | | What habit alone gives |
| a network of its own for one note alone | | | | | | 73.4 | One shared network is better (75.5 on the same clips) |
| a network of its own for two notes | | | | | | | 69.7 against 73.4 |
| + how the overtones fade, measured apart | 74.6 | | | | | | Nothing gained (74.8 without, in the same test) |

The three early practice runs (`pilot-band`, `all`, `allevenly`) predate the backing-artist check.
Use only the later, grouped runs for comparisons with held-out artists.

The rows with a name are in `runs.csv`. The others were made with the scripts in `experiments/string_sound`.

## Would more songs help?

The same training with a part of the other artists' songs:

| Songs | All | Frets 0-4 | 5-7 | 8-9 | 10+ |
|---|---|---|---|---|---|
| none | 64.0 | 78.0 | 51.8 | 40.0 | 35.4 |
| a third | 72.4 | 81.1 | 69.8 | 53.0 | 44.2 |
| two thirds | 73.8 | 81.7 | 71.7 | 56.9 | 45.7 |
| all | 75.3 | 82.3 | 74.2 | 60.3 | 46.3 |

Yes: the last third still gave 1.5 points, most of it above fret 4. So more recordings, and practice songs whose strings are certain (`band.py`).

## Where the wrong strings are

Of the 17.6% wrong before the placing (`whole.py`, today and even, 100 songs):

| Fret | Notes | Right | Points of the error |
|---|---|---|---|
| open | 24% | 92.9 | 1.7 |
| 1-4 | 34% | 86.4 | 4.6 |
| 5-7 | 22% | 78.8 | 4.7 |
| 8-9 | 9% | 77.6 | 2.0 |
| 10-12 | 8% | 59.6 | 3.0 |
| 13 and up | 4% | 54.7 | 1.6 |

- 92% needs more than the high frets: perfect hearing from fret 10 up would give 87%.
- Mistakes come together: 14.9 of the 17.6 points lie where at least a quarter of the notes within a second are wrong as well. The whole hand is
  put in the wrong place, mostly one string aside (five frets off).
- Quiet, covered notes are no worse than clear ones. 6.8 points lie where the weighing is less than 70% sure of itself.

## A layer that reads a whole passage

| | Whole songs |
|---|---|
| Without it | 84.0 |
| Learned from our songs, 30 steps / longer | 83.8 / 80 to 82 |
| Learned from SynthTab's 34,000 guitars, then our songs | 83.2 |
| Only what the hand can reach, some 40 numbers | 84.1 |

It learns our songs by heart, and SynthTab's tabs teach it habits the engine's network already has.

## Listening to 32 clips together

`passage-pilot` used 1,596 practice songs (173,423 clips, 38% at fret 10 or above) from the first
completed parts of seeds 4000–7199. The single-note features of `first` stayed frozen.
The 32-note network got 76.7 on clips (82.5 / 73.9 / 66.2 / 52.6 by fret, 78.8 alone).
Adding it to `gridshort` gave 83.88 / **84.27** / 83.52 on whole songs at shares 0.5 / 0.7 / 1.
The hardest 20 songs rose from 65.1 to 65.7 at 0.7, but the overall score fell 0.22.

Substituting the passage for one listener gave 84.15 with `even` and 84.16 with `g48-5k`.
Of all 170,087 notes, 31,212 also appeared among the clear main-guitar clips. On those notes
the single-note and passage networks got 75.09 and 77.53 when run in the full song, compared
with 76.15 and 77.27 on clips. After placement the third listener fixed 1.65 points but lost 1.87.
It helped frets 5–7 (76.51 to 77.25) but hurt chords (88.50 to 88.13) and the 24 songs with
less than 2% open strings (77.20 to 75.99). At frets 1–4 the result was flat (86.57 to 86.56).

## How much weight to give the sound

At share 0.7, average the two weighers of `gridshort` and `passage-pilot-mix` and get 84.61.
Instead, add 0.35 times the passage listener's log probabilities minus those from the pitch
alone, before taking the 0.7 share. This gave 84.80 (0.25, 0.5, 0.75, 1 gave 84.81, 84.78,
84.62, 84.35). The same extra vote for `g48-5k` gave 84.78 and for `even` 84.47.
The simpler listener explains almost all of the gain. All shares were tried on the train set.

Passing the sound to the existing fingering network in place of its usual clues gave 82.49,
83.01 with a sharper distribution, 82.53 with the passage. Adding half of the change in
its costs to `gridshort` gave 84.74, 84.77, 84.86 respectively. Combining the first change
at 0.3 with an extra 0.25 vote from the single-note listener gave 84.80.

## Speed and width

400 updates, batch 512, one training process at a time, fold 0 only. The last three used the
same pre-drawn batches. The timings include starting the optimizer and graph capture, excluding
loading and sampling in advance. These are timings, not five-fold accuracy estimates.

| Loop | Steps/s | Peak allocated MiB | Fold 0, pooled clips |
|---|---:|---:|---:|
| Original | 61.5 | 2829 | 75.86 |
| Pre-drawn | 56.6 | 2830 | 74.99 |
| CUDA graph, channels last, fused AdamW | 603.1 | 2894 | 74.97 |
| Same with bfloat16 | 675.6 | 2834 | 75.31 |

The full-precision graph run `fast48` got 75.7 on clips (82.5 / 74.8 / 60.4 / 46.7, alone 75.9).
With `even` on whole songs it got **84.80** at 0.7, 54 songs up, 20 down against the engine
(9 by over three points), the lowest 20 from 53.7 to 66.4. At 0.5 and 1 it got 83.95 and 83.81.
`g96-15k` got 75.0 (81.1 / 74.4 / 60.7 / 46.7, alone 74.7), below the smaller network.

`g48-20k` gave 75.4 (82.0 / 75.1 / 60.5 / 46.3, alone 76.9), `g192-15k` 75.0
(81.3 / 75.7 / 60.3 / 46.6, alone 74.0). Stay with 48 channels and 5,000 steps.

## Practice songs don't help whole songs

3,990 practice songs (431,694 clips) raised the clips from 75.7 to 76.5 (82.2 / 76.0 / 62.3 / 49.9) and drawn evenly gave 73.6
(81.7 / 66.1 / 59.1 / 53.3), but whole songs lost 0.2. What limits those is no longer how well one clear note is heard.

## Reading the whole song: the reader

A network that reads whole passages had always learned our 100 songs by heart. `reader.py` learns from SynthTab's 34,000 guitars
instead (38 million notes), and each of their notes borrows what the listeners heard of a real note on that string and pitch.

| Before the placing, 100 songs | Right string |
|---|---|
| Only the notes, only SynthTab, nothing heard | 81.0 |
| + borrowed sounds, 4,000 steps | 83.7 |
| + 1,000 steps of our own songs | 84.3 |

Its loss in training fell from 0.19 to 0.09 while real songs gained little: it seems to learn the lenders' 130,000 sounds by heart. Blurring them by 0.3
gives 83.7 / 84.2 / 84.9 after 500 / 1,000 / 1,500 steps. A blur of 0.6 is too much (82.5 / 82.8 / 83.6).
With the practice songs as lenders too (165,000 more sounds, many of them high ones) it gets 85.0 after 1,000 steps and 85.5 after
2,500, without them 83.8 and 84.3. So these songs help after all, only not where we first used them. With four listeners instead of
two: 84.9 and 85.6 after 1,000 and 1,500. **From fret 10 up it is now 65.2 before the placing** (`ears4`); it was 50.7 when this began.

Different mixtures of these land between 86.0 and 86.8, which is about how far such numbers jump by chance.

## What is still wrong, and how much can be right

Of the 13.4 points that `reader` with `fast-evidence` gets wrong, 12.0 lie where a quarter of the notes within a second are wrong too,
12.3 are one string off, and the 20 worst songs hold 52%.

**Two people don't agree on all strings either.** SynthTab has other people's tabs of a few songs on our train list (never used to learn
from). Where at least four strokes in a row are alike, they put 92% of the notes on the same string as our tab: 12 songs, most of them
100%, probably as one was copied from the other, and Purple Rain 38%. Few songs, but 92 is about where the tabs themselves stop.

## More evidence from the faster listener

`fast-evidence` adds 0.35 of the difference from habit to `fastmix`. At share 0.7, 84.80 to 84.89.
After placement, frets 5–7 rose from 77.27 to 78.14, 8–9 from 75.21 to 76.08 and 10+ from
52.72 to 53.50, but 1–4 fell from 86.75 to 86.60 and open from 92.85 to 92.53.

With `fastmix`, adding half the change in the hand model's costs from hearing the passage gave
85.12, from hearing the single-note listener 85.07. At 0.3 of that change plus 0.25 of the evidence,
in order (extra vote, input to hand model) single/passage 85.05, single/single 84.94, passage/passage
85.11, passage/single **85.15**. At 0.5 of the change and a single-note vote, 85.09 and 84.98.
These are exploratory settings picked on the same 100 songs. The cached set includes 262 notes at
frets 20–22. The engine can place notes only through fret 19. All comparisons retain these notes.

## On the notes the engine finds

98 train songs as the app hears them, weighers trained on those notes (`experiments/string_sound/transcribed.py`), on the notes that
match the tab, by the share of the sound:

| Songs | 0 | 0.3 | 0.5 | 0.7 | 1 |
|---|---|---|---|---|---|
| all 98 | 65.4 | 66.5 | 67.4 | 68.0 | 67.5 |
| tuning found right, 61 | 70.6 | 71.4 | 71.8 | 72.2 | 70.5 |
| tuning found wrong, 37 | 56.8 | 58.5 | 60.0 | 61.1 | 62.5 |

So the sound helps there too once it is weighed on such notes. The first try on validation (below) was weighed on the tabs' notes.
Not the tab's own notes but the engine's costs 11 points, as much as the way to 92%.

The reader for such notes (`found.py`, run `found1`) learned from SynthTab with the whole band mixed in. On the same matched notes, by share:

| Songs | 0 | 0.3 | 0.5 | 0.7 | 1 |
|---|---|---|---|---|---|
| all 98 | 65.4 | 67.1 | 68.2 | 68.4 | 68.0 |
| tuning found right, 61 | 70.6 | 72.4 | 73.6 | 73.5 | 72.5 |
| tuning found wrong, 37 | 56.9 | 58.3 | 59.3 | 60.0 | 60.5 |

Only 45% of the notes the engine places are the main guitar's in the tab. Asking the reader whose a note is doesn't help: it tells the
guitarist's notes from the rest worse (60%, area under the curve) than the engine's own chooser (70%).

**Through the whole app**, 98 train songs, networks that never heard the artist, share 0.5: right string 64.5 to 67.5 (32 songs in standard
tuning), string and fret in any tuning 53.6 to 55.8, exact shape in any tuning 17.5 to 16.9. The shape model still knew the old strings; trained on the new ones, 17.4.

Other readers for such notes, at 0.5 / 0.7: `found2` (also says whose a note is) 68.1 / 68.4; `found3` (four listeners, practice songs lend
too) 68.3 / 68.7; `found1` and `found3` together 68.6 / 68.8. All the same within chance, so the app has the smallest, `found1`.

## Validation with the engine's own notes

`found1`, trained on all train songs, against the engine: string and fret in any tuning 54.2 to 54.9 (29 songs), right string 76.7 to 76.4
(10 songs), exact shape in any tuning 15.8 to 14.2 (22 songs), at a share of 0.5. With a shape model trained on the new strings 13.8. With the old strings for the shapes and the new ones for
the tab only, the shapes stay as they were and the strings keep their gain: that is in the app.

On a ThinkPad's processor (8 threads) it takes 18 seconds for 2,000 notes, 14 of them for the pictures of the notes.

The first try, before the reader:

33 confirmed validation recordings, `fastmix` at 0.7 versus the unchanged engine. Right string on
the 10 eligible standard-tuning songs **76.7 to 73.8**, exact voicing **28.2 to 24.2**. Across tunings,
string and fret on 29 songs 54.2 to 54.1 and exact shape on 22 songs 15.8 to 14.2. Note precision fell
0.1 point, recall gained 0.1. The share of correct voicing notes fell 0.7. Rejected for the app.
