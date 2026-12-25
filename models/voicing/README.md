# The voicing network

Which pitches the main guitar holds in each chord, to be weighed against the shapes.

- Runs in `leadsheet/guitar/voicing.py`, weights in `leadsheet/data/voicing.pt`.
- Trained by `train.py`, after `models.shapes`.

```bash
python -m models.voicing.train            # five-fold check, by artist
python -m models.voicing.train --save     # learn from all train songs and write the app's model
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
