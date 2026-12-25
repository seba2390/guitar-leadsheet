# The fingering network

The string of each note, from the notes alone: where do guitarists play them? It learns from SynthTab first, then from the tabs and the
engine's own notes of our songs. [`stringnet`](../stringnet/README.md) will listen as well.

- Runs in `leadsheet/guitar/fingering.py`, weights in `leadsheet/data/fingering.pt`.
- Trained by `train.py`, after `models.tuning`.

```bash
python -m models.fingering.train            # five-fold check, by artist
python -m models.fingering.train --save     # learn from all train songs and write the app's model
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
