# Does a better separator give better notes?

**Yes, a little, and only for choosing the notes.** The app uses it for that where there is a graphics card. With Stem Fission in place of
Demucs everywhere, and everything learned again from its sound, strings and frets came out clearly worse.

[Stem Fission](https://github.com/facebookresearch/stem-fission) (Meta, December 2026, [paper](https://arxiv.org/abs/2612.27694), code and
weights MIT) splits a recording into voice, drums, bass and the rest. It has **no guitar**: "other" is what is left over. So it can take
the place of Demucs' four-source model, or clean the recording before Demucs' six-source model looks for the guitar in it.

Code `68b464e`, weights at revision `42d524af`, checked against the hashes in their names. Baseline: the engine at `3bc9737` with its
fold models (`drone019`), reproduced exactly in every run. 41 admitted train songs, 36 of them aligned well enough for notes; validation
only for what is named below. No test songs were scored before the release tests at the end. The authors' 17,000 training songs are private, so whether any of ours is among
them can't be told.

## With today's networks

What each way changes is in [replay.py](replay.py). `@notes`: only the note chooser hears the new stems. Means over songs in percent;
behind the change of the mean over artists its 95% interval and how many of 33 artists went up and down.

| 41 train songs | Notes F | Main guitar F | Exact tab F | String and fret | Tuning |
|---|---|---|---|---:|---:|
| Demucs (now) | 69.8 | 58.6 | 48.1 | 79.3 | 92.7 |
| Small, `voc` | 70.5 (+0.7 [+0.1, +1.4], 26/7) | 59.0 | 48.2 | 78.6 | 92.7 |
| Small, `chain` | 70.8 (+1.0 [+0.5, +1.6], 28/5) | 59.7 | 46.5 | 74.5 | 85.4 |
| Small, `other` | 70.7 (+1.1 [+0.1, +2.3], 22/11) | 60.6 | 43.4 | 69.0 | 82.9 |
| **Small, `chain@notes`** | 70.8 (+1.1 [+0.6, +1.6], 30/3) | 59.7 | 49.0 (+1.0 [+0.5, +1.6], 26/6) | 79.5 | 92.7 |
| Small, `vocchain@notes` | 71.1 (+1.3 [+0.4, +2.3], 27/6) | 59.6 | 48.8 | 79.0 | 92.7 |
| Large, `chain@notes` | 70.7 (+0.9 [+0.5, +1.3], 28/5) | 59.5 | 48.7 (+0.7 [+0.4, +1.1], 25/7) | 79.3 | 92.7 |
| Control: Demucs' own "other", `chain@notes` | 69.6 (-0.2 [-0.4, 0.0], 9/24) | 58.4 | 47.4 | 77.9 | 92.7 |

- The notes gain a point, and it is Stem Fission that does it: the same with Demucs' "other" gives nothing.
- The large model (single pass, `medium`) is no better than the small one.
- In place of Demucs everywhere, three to four tunings are lost, and strings and frets with them: the tuning profiles learned from
  Demucs' stems.
- Chords, key, beats and tempo hardly move: most of what decides them is heard in the whole recording.
- On validation `chain@notes` with the small model gave notes F 73.7 to 75.7 and exact tab F 48.6 to 51.0. That is six songs by four
  artists, none of them worse in notes F.

These are the best of about twenty comparisons on the same songs; the intervals don't account for that.

`python -m experiments.fission.learn small`: the note chooser learned again from the 36 songs, against a control that did the same.
Notes F 68.2 to 69.2 with the new guitar in place of the old, 69.3 with both, 68.3 with both and "other" for the band (there the
main guitar gains 3.3, at the cost of the other players' notes). Learning again adds nothing to the point it already had.

## Everything learned again from its sound

`voc` for the band, `chain` for the guitar alone, its bass and other for what lies low, in all 132 songs that teach and the 8 of
validation. Then every model that hears a separated guitar was learned again in the usual order, each outer fold without its artists:
notes, chords, key, tuning, fingering, voicing, tuning profiles, both string listeners and the string reader ([full.py](full.py)).
Shapes, tempo and all practice from tabs or computed sounds hear no separated guitar and stayed.

| | 41 train songs, before | after | 8 validation songs, before | after |
|---|---:|---:|---:|---:|
| Notes F | 69.8 | 70.7 (+0.8 [0.0, +1.7]) | 73.7 | 75.1 |
| String and fret | 79.3 | 72.5 (-6.8 [-12.7, -1.9]) | 75.1 | 51.9 |
| Sounding tuning | 92.7 | 90.2 | 87.5 | 75.0 |
| Exact chord shape | 23.9 | 22.8 | 11.4 | 9.8 |
| Chords (major or minor) | 78.7 | 78.9 | 79.8 | 79.7 |

The reader itself placed the notes no worse than before (72.6% of them right against 71.1%, before the hand is followed), but whole songs moved to
another place on the neck. The same happened without learning again (74.5 with `chain`), so it is the sound: its "other" has no
bass, and the lowest notes of a guitar may go with it. Not studied further.

## In the app

The engine's own code (`leadsheet/sound/fission.py`, the same samples as the authors' to 254 dB) on the 49 train and validation songs,
Demucs as before and only the note chooser hearing the cleaner guitar. The authors begin a stretch of 8 seconds every 4 seconds; every 7
seconds is 1.7 times as fast and as good, so the app does that.

| | before | every 4 s | **every 7 s** |
|---|---:|---:|---:|
| Train: notes F | 69.8 | 70.8 (+1.0 [+0.6, +1.5]) | 70.8 (+1.0 [+0.5, +1.5]) |
| Train: right string and fret | 79.3 | 79.6 | 79.6 |
| Train: exact shape / standard only | 23.9 / 31.7 | 23.9 / 30.9 | 24.0 / 30.9 |
| Validation: notes F | 73.7 | 75.7 | 75.8 |
| Validation: right string and fret | 75.1 | 76.4 | 75.9 |
| Validation: exact shape | 11.4 | 11.8 | 12.0 |

Tuning, capo, key, tempo and bars don't change; chords by less than 0.1. "Standard only" is one of ten songs.

Without a graphics card it is left out: on 8 processor cores of a server it took about 3 minutes for each minute of music.

## The release tests of 2026-12-30

The engine with this and everything else on main since 0.1.8 was scored on the 43 test songs, by averages only, and **not released**. Mean
over songs, and the mean change over 34 artists with its 95% interval:

| | 0.1.8 | main with Stem Fission | |
|---|---:|---:|---:|
| Notes F (35 songs) | 69.0 | 70.0 | +1.0 [+0.4, +1.6] |
| Right string and fret (35) | 53.3 | **47.3** | -5.7 [-11.2, -1.1] |
| Exact chord shape (25) | 11.1 | 11.9 | +0.8 [0.0, +1.9] |
| Sounding tuning, capo, key, tempo, time signature | | | the same |

The notes gain what they gained on the other songs. The strings lose what [following the hand](../attacks/README.md#following-the-fretting-hand)
had gained there (68.2 to 76.9 on the 43 development songs; Stem Fission changed 0.3 of it). That it is the hand is inferred from those
songs.

So the hand is left out (`hand_position` is off) and the notes are placed as in 0.1.8. That candidate, first scored on the development
songs, was the **second and last** to be scored on the test songs, and became 0.1.9:

| Mean over songs | 43 development songs, 0.1.8 | 0.1.9 | 43 test songs, 0.1.8 | 0.1.9 |
|---|---:|---:|---:|---:|
| Notes F | 69.3 | 70.5 | 69.0 | 70.0 |
| Right string and fret | 68.2 | 68.2 | 53.3 | 54.1 |
| Exact chord shape | 19.9 | 20.1 | 11.1 | 11.9 |
| Exact chord shape, standard tuning only (8 and 12 songs) | 29.6 | 28.7 | 13.6 | 14.9 |
| Right string, standard tuning only (15 and 21 songs) | 62.2 | 61.5 | 72.5 | 73.8 |

Every other score is within 0.1. With `clean=off` as well, the development scores are those of 0.1.8 exactly.

## On an Apple chip

On GitHub's virtual M1, PyTorch (2.9 and 2.16) got a linear layer with a bias wrong on Metal: 15 dB from the processor's result, while the
same product with the bias added after it was right to 129 dB. An M1 Pro gets both right (122 dB). As nothing tells the two apart, the
engine always adds the bias by itself on Metal (`leadsheet/device.py`, for all networks). A stretch of 8 seconds then matches full
precision to 54 dB (voice) and 58 dB (other) on GitHub's Mac, as closely as on the NVIDIA card the scores come from, and takes 1.7
seconds. The songs were not scored on a Mac.

A Mac shares its memory with the graphics. GitHub's has 7 GB: there Stem Fission ran out of it, or left too little for the networks after
it. So it runs from 16 GB on, and hands its memory back; a Mac with less chooses the notes as 0.1.8 did.

## To repeat it

`separate.py` runs in Stem Fission's own environment, the rest in the engine's:

```bash
python separate.py RUNS IDS small --model v1-Small --quality medium --weights DIR
python -m experiments.fission.replay small small:voc small:chain small:chain@notes --check BASELINE
python -m experiments.fission.full stems RUNS     # then hear, base, listeners, reader, measure
```
