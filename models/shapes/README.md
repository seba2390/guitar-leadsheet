# The shape network

The whole shapes guitarists hold. From SynthTab only: our songs are so few that it learned them by heart. So there is one model and no
five-fold check; `python -m benchmark.run --set tuning --opt tuning=tab` scores it.

- Runs in `leadsheet/guitar/shapenet.py`, weights in `leadsheet/data/shapes.pt`.
- Trained by `train.py`, after `models.fingering`.

```bash
python -m models.shapes.train
```

What it scored in each version is in [benchmark/OVERVIEW.md](../../benchmark/OVERVIEW.md); how all models are trained in [models/](../README.md).
