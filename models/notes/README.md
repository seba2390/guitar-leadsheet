# The note chooser

Which of all the notes heard would a transcriber write in the tab? Two sets of small decision trees, with and without
MuScriptor's notes. Each looks twice: the second look knows what the first made of the other notes.
When no MuScriptor examples are available, only the ordinary trees are written and used.
For each held-out fold, the second look trains on first looks that excluded both that fold
and the training example's own fold. The app's second look uses ordinary out-of-fold predictions.

- Runs in `leadsheet/notes/notechooser.py`, weights in `leadsheet/data/notes.npz`.
- Trained by `train.py`, after the engine has heard the songs (`python -m benchmark.run`).

```bash
python -m models.notes.train            # five-fold check, by artist
python -m models.notes.train --save     # learn from all train songs and write the app's model
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
