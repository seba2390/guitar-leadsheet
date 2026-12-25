# The tuning finder

The guitar's tuning and capo. A network that learned from SynthTab which notes lie well under the hand in each tuning (`--net` makes
it anew), weighed with the lowest notes and the sort of song, which our songs teach.

- Runs in `leadsheet/guitar/tuningfinder.py`, weights in `leadsheet/data/tuning.npz`.
- Trained by `train.py`, after `models.key`.

```bash
python -m models.tuning.train            # five-fold check, by artist
python -m models.tuning.train --save     # also write the app's model
python -m models.tuning.train --net --save  # fresh SynthTab network, five folds and app fit
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
