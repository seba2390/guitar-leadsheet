# The checklist every song must pass

No song may train, choose or test a model before it has passed every rule here. The code enforces it:
`catalog.load`, `catalog.tab_of`, `recordings.audio_of`, `catalog.keep_learned` and the prepared training clips all
raise `NotAdmitted` for a song without a valid pass. **Don't work around that, and don't loosen a limit to get a song in.**
Limits change only when the maintainer says so.

| # | Rule | Limit |
|---|---|---|
| 1 | The tab has a real guitar (not the track `@$Chords$@`) | |
| 2 | The guitar plays in enough bars | 30% (50% for the first hours, lowered by the maintainer) |
| 3 | It is the only guitar: no lead and rhythm guitar | exactly 1 |
| 4 | It has six strings | 6 |
| 5 | A hand can play it, and there is enough of it | 2% impossible at most, 100 notes |
| 6 | There is a video, and its audio is here | |
| 7 | It is the usual version: not live, a cover, a remix, sped up | by the video's title |
| 8 | The guitar can be heard once it is separated | 20 dB below the whole at most |
| 9 | Tab and recording are equally long, without silence at either end | 7 seconds |
| 10 | They are at the same pitch: the tab fits as written better than in any of the other eleven keys | |
| 11 | They stay in time: the tab never has to leap to follow, and the guitar is where the tab has it | 2 seconds within ten; 80% of the ten-second pieces |
| 12 | The guitar's notes are heard in the separated guitar when the tab has them | 50% |
| 13 | No song is there twice | |
| 14 | No artist is in two splits | |
| 15 | Tab and recording are the files that were checked | |

```bash
python -m benchmark import DIR      # take in new songs and better files: checks them, and says why one fails
python -m benchmark admit           # check every song whose files or rules changed
python -m benchmark admit SONG ...  # check these again
python -m benchmark prune           # take the songs without a pass off songs.csv
```

**When only the recording fails** (rules 6 to 12), the check looks for a better video itself: it tries up to six others by the
same rules and keeps the best that passes them all. `data/videos-tried.csv` has what was tried and why it failed.

**A song that fails** leaves the repository: its row goes from `songs.csv` to `data/waiting.csv`, its numbers to `data/failed.csv` and its files to
`data/not-admitted/`, all local. A better tab or recording
brings it back: `import` checks it again.

| File | What is in it |
|---|---|
| `limits.py` | Every limit, and nothing else decides |
| `tab.py`, `recording.py`, `match.py` | What is measured: the tab, the recording, the two together |
| `collection.py` | The rules about the songs together |
| `passes.py` | `../passes.csv`, which has the songs that passed, and the gate |
| `check.py` | Runs it all, and looks for better videos |
| `passages.py`, `second.py` | What is measured of a passage, and the signs of a second guitar |
| `parts.py`, `isolated.py` | `../passages.csv` and its gate; runs the passage rules |

`passes.csv` has the numbers, not a verdict: whether a song passes is worked out from them each time. When the measuring code
changes, all songs have to be measured again; when a limit changes, they are judged again by themselves.

The numbers don't come from the app's own networks (only the separation is the same): a song must not get in because the
engine does well on it.

## Songs with several guitars: passages

A song with several guitars fails rule 3 and is never scored. But where one of its guitars plays alone, that passage can teach.
Each guitar that has such passages is a **part**, `artist-title~TRACK`, with a row for each passage in `../passages.csv` and its song in
`../supplement.csv`. Parts are for training only: `catalog.lessons()` gives the train songs and the parts, `catalog.load()` never gives a part,
and `catalog.read_tab` gives only the notes and chords inside the admitted passages. LEADSHEET_SUPPLEMENT=off leaves the parts out.
For an experiment reserving validation and test artists entirely, `LEADSHEET_SUPPLEMENT=train-artists` leaves those artists'
parts out of `catalog.lessons()` without changing admission, the benchmark or the SynthTab exclusion list.
Use the same setting throughout preparation and training in a fresh workspace.

```bash
python -m benchmark passages             # check every waiting song with several guitars whose files or rules changed
python -m benchmark passages SONG ...    # check these again
python -m benchmark.run --passages       # let the engine hear their recordings, before the models learn from them
```

A passage must be named by the supplied annotation (`X.guitars.json`) **and** follow from the tab: no other fretted instrument sounds
in it, has rung for a second before it, or starts within a quarter second after it. Limits that the whole song has to meet are the ones above.

| Rule | Limit |
|---|---|
| The recording: usual version, length, pitch, leaps | rules 7, 9 and 10 and the leaps of 11, of the whole song |
| Six strings; a hand can play it | 6; 2% impossible at most |
| Long enough, and enough in it | 4 seconds, 8 notes, 3 different ones; no minimum for the part as a whole |
| The guitar can be heard | 20 dB below the whole at most |
| It stays in time | leaps at most 2 seconds; 80% of its ten-second pieces |
| Its notes are heard, more of them than luck gives | 50%, 2.33 standard deviations over chance |
| They are heard better than in other keys or at other moments | by 5 points; at all |
| Its attacks are where the tab has them | 0.07 seconds |
| **No other guitar that the tab leaves out:** loud pitches that no written note explains | 24% |
| pitches that sound for each written one | 2.03 |
| how widely the separated guitar is spread between left and right | 0.36 |

The last three limits are what nine in ten windows of songs with a single guitar stay under.

**Another version of a benchmark song may not teach:** the same title by the same artist, or by anyone when the benchmark's song is in
validation or test. Nothing else about the splits keeps a song out. Its artist may have validation or test songs, and the split it was drawn for before it
failed doesn't count: parts are always `train`. A validation or test song whose artist taught a model by passages is scored with that
model's five-fold one that never heard the artist (`models` in `benchmark/run.py`).

Tried on 2026-12-26 on 37 songs with one guitar and 45 with several; the share that passes every rule:

| | |
|---|---:|
| Songs with a single guitar, cut into windows | 50% |
| Passages in which one guitar plays alone | 39% |
| The same with a second guitar playing that we took off the tab | 9% |
| ... that doubles the same part | 16% |
| Notes moved to another key; another song's recording | 0% |
| 0.15, 0.3 and 1 second late | 3%, 1%, 5% |
| One bar late; four bars late (often a real repeat) | 7%, 18% |

So some passages with an unwritten second guitar still get in, mostly one that plays the same notes.

## Where the limits come from

Measured on 2026-12-25 on 166 train songs, and on the same tabs broken on purpose.

| | Right tab | Broken tab |
|---|---|---|
| Fits best at its own pitch | all | none when moved up a half step or a fifth |
| Leaps at most 2 seconds (every second song) | about 80% | about 10% with 12 or 25 seconds cut out, almost none with its halves swapped |
| Notes heard, half the songs | 73% or more | 36% when looked for at the wrong moment |

**What it can't tell:** the same notes in another tuning or with a capo sound the same, so no rule proves that the tab's tuning is
right. A live recording whose title doesn't say so passes when it follows the tab. A second guitar that the tab
leaves out isn't noticed.

**Data that isn't songs** (GuitarSet, Guitar-TECHS, SynthTab, computed notes) has no video. It may be used for training only, and
`limits.OUTSIDE` lists what is allowed.
