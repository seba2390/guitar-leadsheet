# The key finder

The key and mode: how much the chords, cadences, phrases and madmom's network count.

- Runs in `leadsheet/harmony/keyfinder.py`, weights in `leadsheet/data/key.json`.
- Trained by `train.py`, after `models.chords`.

```bash
python -m models.key.train            # five-fold check, by artist
python -m models.key.train --save     # learn from all train songs and write the app's model
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
