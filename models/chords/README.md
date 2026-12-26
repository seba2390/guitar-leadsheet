# The chord namer

The name of each chord, from everything heard on a beat, weighed by a little network.

- Runs in `leadsheet/harmony/chordnamer.py`, weights in `leadsheet/data/chords.npz`.
- Trained by `train.py`, after `models.notes`.

```bash
python -m models.chords.train            # five-fold check, by artist
python -m models.chords.train --save     # learn from all train songs and write the app's model
```

It trains for a fixed number of updates (`UPDATES`), not of rounds: 12 rounds were enough with some 200 songs, but with the 25
that passed the checklist they were 60 updates, and minor chords came out major.
[The numbers](../../experiments/clean/README.md#the-chord-names-were-trained-too-little).

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
