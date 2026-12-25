# The tuning network

How the guitar is tuned, and where the capo is. A wrong tuning puts nearly every note on the wrong fret, and today's finder
(`leadsheet/guitar/tuningfinder.py`) is wrong for about two songs in five. This module **listens**, and tries every tuning on.
It is being built: the app doesn't use it yet. [RUNS.md](RUNS.md) has what every try gave.

## How it works

The networks themselves are in `leadsheet/guitar/tuningnet.py`; here they are trained.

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
what the ear heard of a real note on the same string and fret.

```bash
python -m models.tuningnet.songs SONGS.txt --jobs 24        # what the engine hears in our train songs, after benchmark.run
python -m models.tuningnet.spectra --jobs 40                # their raw spectra
python -m models.tuningnet.lownet train --fold 0 1 2 3 4    # then: lownet score
python -m models.tuningnet.ear NAME:blind=1,steps=5000,drop=.5,smooth=.1 --fold K
python -m models.tuningnet.realtabs FOLDER                  # guitar parts of real tabs, for --tabs
python -m models.tuningnet.practice --jobs 60               # --real: only the passages of real tabs
python -m models.tuningnet.train NAME --ear EAR --fold K    # then: --score
python -m models.tuningnet.combine NAME+chromagram+histogram
```

Everything is five-fold by artist: no network is scored on an artist it, or what it learned from, has heard.
