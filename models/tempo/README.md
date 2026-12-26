# The tempo chooser

Whether a guitar recorded alone is counted at the beat tracker's tempo, at half or at double it. With a band the tracker is followed.

- Runs in `leadsheet/rhythm/meter.py`, weights in `leadsheet/data/tempo_choice.json`.
- Trained by `train.py`, from the strummed recordings of [GuitarSet](https://zenodo.org/records/3371780) (CC BY 4.0) and the train songs.

```bash
python -m models.tempo.train GUITARSET            # check, by player and artist
python -m models.tempo.train GUITARSET --save     # learn from all of it and write the app's model
```
