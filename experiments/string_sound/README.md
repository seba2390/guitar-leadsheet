# Which string is it? Hearing it in the sound

A test of whether a small network can tell from the sound alone which string a note was played on. Not in the engine yet.
**What lasts of this is in [`models/stringnet`](../../models/stringnet/README.md), with the log of all runs.** Trained on another machine; the clips and recordings are not in this repository.

- `clips.py`: a note as a picture of its overtones, from just before the attack to 0.3 s after. A thicker string
  stretches its overtones slightly more, and that shows here.
- `gset.py`, `g1.py`: GuitarSet's notes that sound alone. A pickup on each string recorded which one was played.
- `many.py`: GuitarSet's notes with others sounding too; one shared network against one for each number of notes.
- `stems.py`, `songs.py`: the guitar of the train songs by itself, and their clear notes with the tab's strings.
- `synth.py`, `zero.py`: notes made from the physics of strings, and how far they carry.
- `full.py`: every note of whole songs, mixed with what the engine chooses by itself.
- `st.py`: training on the songs, tested on artists the network never heard. `pipe.sh` runs it all.

## Results

**GuitarSet**, each of the six players left out in turn, right string (one string for each note, within one hand's reach):

| Notes at once | From the pitches alone | One shared network | A network of its own |
|---|---|---|---|
| 1 | 66.0% | **93.9%** | 93.4% |
| 2 | 68.9% | **93.1%** | 89.0% |
| 3 | 78.5% | **95.7%** | 91.9% |

The shared network is better throughout: it learns the same thing from all of them. (A first test, on 12,224 of the clearest
single notes, gave 96.0% against 66.1%.) GuitarSet is clean acoustic guitar, probably the same one throughout.

**Songs are harder.** `stretch.py` measures, without a network, how much the overtones are stretched (times a million, of
the open string, median, by the tab's string):

| | E | A | D | G | B |
|---|---|---|---|---|---|
| Physics, electric guitar | 193 | 77 | 46 | 123 | 53 |
| Clean guitars in the songs | 151 | 71 | 57 | 95 | 35 |
| Distorted guitars in the songs | 75 | 11 | 2 | 1 | |

So clean notes carry their string, also in a band and after separation, and the tabs mostly name it right. Distortion hides
it. `synth.py` makes notes from that physics, with every kind of guitar in them; a network that heard only those gets 67%
of GuitarSet's single notes, against 27% from the pitch.

**Trained on the songs too**, 28,258 clear notes of 95 train songs (one in ten; `songs.py` says why the others were left
out), tested on artists the network never heard, right string:

| Notes at once | From the pitches alone | GuitarSet only | Songs only | Made-up notes, GuitarSet and songs |
|---|---|---|---|---|
| 1 | 70.3% | 66.8% | 73.7% | **75.9%** |
| 2 | 63.6% | 65.4% | 70.6% | **71.8%** |
| 3 | 63.9% | 71.5% | 75.2% | **76.6%** |

**Whole songs** (`full.py`, `mixer.py`: all the tab's notes of 100 train songs, artists never heard):

| | Right string | The 22 songs under 70% |
|---|---|---|
| The engine's fingering network | 80.1% | 52.9% |
| With the sound, a fixed weight | 81.1% | 58.9% |
| With the sound, `mixer.py` decides how much | **81.6%** | **61.9%** |

Teaching the fingering network itself to listen to it (`refit.py`) gave less: 80.8%. Learning each song's own strings from
the notes already placed (`adapt.py`) gave 0.3 on 48 songs, with an earlier network.

**A second round** (`pipe4.sh`, `pipe5.sh`): up to six notes at once (52,974 clips of 100 songs), 164,970 made-up notes and a
larger network. Single notes are no better (75.4%), whole songs a little. Through the engine's own placing (`final.py`,
`blend.py`), 100 train songs, artists never heard, notes as in the tab:

| | Right string | Songs up / down | The 20 songs under 70% |
|---|---|---|---|
| The engine | 81.6% | | 53.4% |
| With the two rules | 81.7% | 12 / 5 | 53.7% |
| First round, half the mixer and half the engine | 83.5% | 50 / 13 | 60.0% |
| Both rounds averaged, half and half | **83.8%** | 56 / 14 | 61.3% |
| Both rounds averaged, the mixer 0.7 | 84.0% | 50 / 24 | 63.6% |

The share was picked on these same songs, so it is a little flattering. Not measured yet: the engine's own notes of the
recordings (`found.py`), which have mistakes and other players among them.

**25 December.** `stack.py`, `stack2.py` (several networks, the stretch and a note's repeats weighed together), `fourth.py` (even drawing),
`inputs.py` (inputs prepared), `lots.py`, `passage.py`, `handlayer.py` (a layer over the passage), `decay.py` (how overtones fade), `curve.py`
(do more songs help?), `band.py`, `sixth.py` (practice songs): results in `../../models/stringnet/RUNS.md`.
