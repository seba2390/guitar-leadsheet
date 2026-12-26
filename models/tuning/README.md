# The tuning finder

The fallback when one setting is supplied or the four pitch views for
[automatic tuning](../tuningnet/README.md) are unavailable.
A network that learned from SynthTab which notes lie well under the hand in each tuning (`--net` makes
it anew), weighed with the lowest notes and the sort of song, which our songs teach.

- Runs in `leadsheet/guitar/tuningfinder.py`, weights in `leadsheet/data/tuning.npz`.
- Trained by `train.py`, after `models.key`.

```bash
python -m models.tuning.train            # five-fold check, by artist
python -m models.tuning.train --save     # also write the app's model
python -m models.tuning.train --net --save  # fresh SynthTab network, five folds and app fit
```

The [benchmark](../../benchmark/OVERVIEW.md) measures the complete engine, not this finder alone. See [models/](../README.md) for the training order.
