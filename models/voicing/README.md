# The voicing network

Which pitches the main guitar holds in each chord, to be weighed against the shapes.

For standard intervals (also with a capo or a uniform change in pitch), the
shape network proposes fingerings. For different intervals the engine searches
the playable library directly, scoring expected pitch overlap and favouring
easy reaches. Two strings sounding in unison only count once. See the
[comparison](../../experiments/neck/README.md#what-happens-to-chord-diagrams).

- Runs in `leadsheet/guitar/voicing.py`, weights in `leadsheet/data/voicing.pt`.
- Trained by `train.py`, after `models.shapes`.

```bash
python -m models.voicing.train            # five-fold check, by artist
python -m models.voicing.train --save     # learn from all train songs and write the app's model
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
