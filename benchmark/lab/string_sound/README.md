# Which string is it? Hearing it in the sound

A test of whether a small network can tell from the sound alone which string a note was played on. Not in the engine yet.
Trained on another machine; the clips and recordings are not in this repository.

- `clips.py`: a note as a picture of its overtones, from just before the attack to 0.3 s after. A thicker string
  stretches its overtones slightly more, and that shows here.
- `gset.py`, `g1.py`: GuitarSet's notes that sound alone. A pickup on each string recorded which one was played.
- `many.py`: GuitarSet's notes with others sounding too; one shared network against one for each number of notes.
- `stems.py`, `songs.py`: the guitar of the train songs by itself, and their clear notes with the tab's strings.
- `st.py`: training on the songs, tested on artists the network never heard. `pipe.sh` runs it all.

## Results

| Notes that sound alone, GuitarSet, a player it never heard | Right string |
|---|---|
| Guessing from the pitch | 66.1% |
| Hearing it | **96.0%** |

12,224 notes, each of the six players left out in turn. GuitarSet is clean acoustic guitar, probably the same guitar
throughout, so songs will be harder.
