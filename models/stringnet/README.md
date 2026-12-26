# The string network

The same note can be played at up to six places on a guitar. The engine picks one from the notes alone (`leadsheet/guitar/fingering.py`)
and is right for 82% of them. This network **listens**: a thick string stretches its overtones more than a thin one, and rings
and fades differently. The app places the notes of the tab with it; the chord shapes don't use it. **The goal is 92% of the notes on the right string, over the whole neck.**

- [RUNS.md](RUNS.md): what every training run gave. `runs.csv` has the numbers, written by `train.py`.
- [DECISIONS.md](DECISIONS.md): what was decided and why, and what didn't work.

## How it works

1. The recording is separated as the engine does it, and the guitar is kept.
2. Each note becomes a **picture of its overtones** (`leadsheet/guitar/overtones.py`): how loud each of the first 24 is, exactly where it should be and
   just beside it, at eight moments around the attack. With it go the sound's overall colour at three moments, the notes that
   sound at the same time, where their overtones cover this note's, and the tuning.
3. A small convolutional network (`leadsheet/guitar/stringnet.py`, 0.4 million numbers) says how likely each of the six strings is.
4. Its answer is weighed against the engine's own, against what it says of the same note elsewhere in the song, and against where
   the hand is (`whole.py`). Then the engine places the notes as it always does.

5. `reader.py` reads the whole song with all that was heard, instead of step 4. It learned from SynthTab's tabs, whose notes borrow
   the sounds of real ones. `found.py` does the same for the notes the engine finds itself, with the rest of the band in between.

## What it learns from

| Source | Strings known from | Sounds like our songs | Made by |
|---|---|---|---|
| `songs`, `new` | the tab, which is sometimes wrong | yes | `songs.py` |
| `band` | certain | nearly: real band, real separator | `band.py` |
| `guitarset` | a pickup on each string | no: clean acoustic guitar | `guitarset.py` |
| `made` | certain, computed | no | `made.py` |

All clips lie in `models/stringnet/data/`, which is local and never committed: they are cut from recordings.

The **trained networks** are in `weights/`, a folder for each run with its settings: `fold0.pt` to `fold4.pt` never heard a fifth of the
artists, `net.pt` is a single one that heard no songs. `first` heard no songs and is what `cleaneven` starts from, `cleanfast` and `cleaneven` are the app's listeners, and
`habit` only knows the pitches (`train habit --deaf --from nothing`). Commit the runs that are the best, or that others start from; not every try.
The [current fit](../../experiments/neck/README.md) excludes the old synthetic band practice.
`fast48` and `even` remain for the earlier listener experiments, not the app.

## Training

```bash
python -m models.stringnet.songs songs                      # clips of the train songs
python -m models.stringnet.guitarset FOLDER                 # of GuitarSet
python -m models.stringnet.made 9000                        # made-up notes
python -m models.stringnet.stretch                          # shared prior from made-up notes only
python -m models.stringnet.band backs                       # and practice songs (--part I N runs several at once)
python -m models.stringnet.band songs 0 240
python -m models.stringnet.band pack
# Older practice songs need the generator logs to identify the backing artist
python -m models.stringnet.band pack 4000 8000 --logs logs/song*.txt

python -m models.stringnet.train first --first --share guitarset=.3 made=.7 --steps 8000
python -m models.stringnet.train NAME --share songs=.55 guitarset=.15 made=.3 --why "what this should show"
# --gpu --fast pre-draws the samples and captures the CUDA training loop
python -m models.stringnet.train --show                     # every run so far

python -m models.stringnet.whole notes                      # all notes of whole songs
python -m models.stringnet.whole hear NAME
python -m models.stringnet.whole weigh ALL --runs NAME ...  # the score that counts
python -m models.stringnet.reader before --steps 12000 --pace 4e-4        # reads tabs, hears nothing (graphics card)
python -m models.stringnet.reader NAME --fold K --blur 0.3 --own 1000    # K from 0 to 4
python -m models.stringnet.reader NAME --score --also OTHER
python -m models.stringnet.compare OLD NEW                 # after placement, by fret and by artist
```

The app's own model learns from the notes the engine finds, among them other players':

```bash
python -m models.stringnet.found bands
python -m experiments.string_sound.transcribed --prepare --runs cleanfast cleaneven --gpu
python -m models.stringnet.found hear --runs cleanfast cleaneven
python -m models.stringnet.found NAME --runs cleanfast cleaneven --fold K --steps 3000 --own 1000  # K from 0 to 4
python -m models.stringnet.found NAME --runs cleanfast cleaneven --all --steps 3000 --own 1000
python -m models.stringnet.found NAME --runs cleanfast cleaneven --save
python -m benchmark.run --set train --tag before --opt string_model=off
```

A run is five networks, each without a fifth of the artists, some 15 minutes each on four threads. **Every number is of artists
the network never heard**, and only of train songs. Validation songs choose what goes into the engine, by their averages; test
songs are for a release ([benchmark/README.md](../../benchmark/README.md)).

## Rules

- Every run gets a `--why` and stays in `runs.csv`, also when it lost. Say in RUNS.md what it taught us.
- Change one thing at a time, and compare on the same clips. `songs.npz` stays as it is; songs added later go to `new.npz`.
- Clips say how well it hears. What counts is whole songs through the engine's own placing.
- Mind the computer: look at free memory and disk before starting, and leave a few GB free.
