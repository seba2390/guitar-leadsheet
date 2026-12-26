# The tuning network

How the guitar is tuned, and where the capo is. A wrong tuning can put every note on the wrong fret.

## Whole-recording profiles

`leadsheet/guitar/resonance.py` measures which pitches ring across the recording. GuitarNet
and Dettato each get one vote per pitch per second on two stems: guitar alone and the
wider mix. The scorer compares open strings, persistent low notes and pitches below
each proposed guitar. For close calls it also considers how many frets beyond
one hand's reach a wrong answer could move the notes. It does not need the
transcription to be right first. A capo and a change of tuning can sound
identical; the reported name is a convention.

With the fixed pitch frames cached, run `LEADSHEET_SUPPLEMENT=train-artists python -m models.tuningnet.profiles`.
This writes five artist-held-out vectors and the app vector to the `tuningnet` files,
**replacing** the older bundles. Only complete seconds within a single admitted
passage can teach. Each fit estimates 48 coefficients and their scales from its
training partition. The additional interval families use fixed penalties, not fitted
class weights. See the [checks and recipe](../../experiments/neck/README.md).

The engine uses the profile when tuning and capo are automatic and all four
views are available. Otherwise the [finder](../tuning/README.md) respects
any supplied settings and estimates what is missing.

## Earlier listener bundles

[RUNS.md](RUNS.md) records the earlier experiments. To reproduce the old
comparison, use a separate workspace with the original listener weights.

The networks themselves, and `find`, which the engine calls, are in `leadsheet/guitar/tuningnet.py`; here they are trained. Without
a band around the guitar, or with few notes, the engine leaves the tuning to the finder alone.

1. **The low-note network** (`lownet.py`) looks at the raw spectrum (a constant-Q transform) of the guitar, of what is left without
   the bass, and of the bass, and says of every pitch whether the guitar plays it. Low notes tell a tuning best, and are most often the bass's.
2. **The ear** (`ear.py`) hears one note's overtones and says on which string and fret it sounds. It isn't told the pitch, so what it
   says holds in any tuning.
3. **The judge** (`Judge`) reads a passage under one tuning after another: on which fret of each string would each note lie, and
   what did the ear hear there? It says how much that looks and sounds like a guitar. It never sees a tuning by name, so it can judge one
   it never practised.
4. **Clues** (`clues.py`, `more_clues.py`) are measured without a network: the chromagram, how often and how long each pitch sounds.
5. `combine.py` weighs all of it, with today's finder and how usual each tuning is (`ways.py`).

The judge practises on SynthTab's guitars, written anew for 20 tunings (`practice.py`). They have no sound, so each note borrows
what the ear heard of a real note on the same string and fret. The shared practice passages
use simulated confidence, not statistics of the train set. Each judge uses notes, low-note
predictions and ear features from its own fold throughout. Saving the five models also
requires their calibration arrays: rerun the trainers rather than copying older predictions.

```bash
python -m models.tuningnet.songs SONGS.txt --jobs 24        # what the engine hears in our train songs, after benchmark.run
python -m models.tuningnet.spectra --jobs 40                # their raw spectra
python -m models.tuningnet.lownet train --fold 0 1 2 3 4    # then: lownet score
python -m models.tuningnet.ear blindlong:blind=1,steps=5000,drop=.5,smooth=.1 --fold K
python -m models.tuningnet.practice --jobs 60               # SynthTab only; --real is a separate run
python -m models.tuningnet.train NAME --ear blindlong --fold K    # then: --score
python -m models.tuningnet.clues --jobs 20                  # for combine, not required by save
python -m models.tuningnet.combine NAME+chromagram+histogram
python -m models.tuningnet.save NAME                        # the app's network, and those that score the train songs
```

Everything is five-fold by artist: no network is scored on an artist it, or what it learned from, has heard.

## Repeating the tuning comparison

Finish every fold before scoring. Each worker keeps roughly 10 GiB of practice notes in main memory
and some 11 GiB of network and activations on the GPU, so five folds at a time fit a 95 GiB GPU.
Check the exit status of each worker. Scoring checks the held-out song IDs and predictions in each fold.

For `hears2` and `hard3`, use the same `--ear blindlong --drop .15 --steps 3000 --batch 48 --real 6`.
Train `hears2` first. Add `--hard hears2` for `hard3`, then also `--tabs` for `tabs4`.
Compare the same clues and the same regularization (`held 5` in the output of `combine`).

```bash
python -m models.tuningnet.train hears2 hard3 tabs4 --score
python -m models.tuningnet.combine hears2+chromagram+lownet hard3+chromagram+lownet tabs4+chromagram+lownet
python -m benchmark.run --set validation --tag tune-current
python -m models.tuningnet.validation --prepare --jobs 6
python -m models.tuningnet.validation chromagram+lownet hears2+chromagram+lownet hard3+chromagram+lownet tabs4+chromagram+lownet
```

Validation uses the five judges' average. The weights that combine their scores with the finder and the
clues are fitted on train predictions only. Rerun `--prepare` when the recordings or the engine change.
Validation features are kept separately in `models/stringnet/data/tuning-validation/`.

To try a single judge trained on all train songs, repeat the saved training settings in dependency order.
The five listeners' outputs are averaged before the judge. This writes `all.pt` alongside the fold weights
and leaves the app and train predictions alone.

```bash
python -m models.tuningnet.train hears2 --all
python -m models.tuningnet.train hard3 --all
python -m models.tuningnet.validation --all hard3+chromagram+lownet
```
