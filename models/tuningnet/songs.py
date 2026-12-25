"""What the engine hears in our own train songs, kept for training: every note before a tuning is chosen, its picture, the
chances today's finder gives each tuning, and what the tab says is right.

python -m models.tuningnet.songs SONGS.txt --jobs 20      # after benchmark.run has heard the songs"""
import argparse
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmark import catalog, run, score, tabs
from leadsheet.guitar import overtones, stringnet, tuningfinder
from ..common.folds import FOLDS, fold, held_artist
from ..stringnet import data

HEARD = data.FOLDER / "tuning"


class Enough(Exception):
    pass


def measured(song, held=None):
    """Only what the engine heard. Validation uses this without opening the reference tab."""
    import soundfile as sf
    import torch
    torch.set_num_threads(1)
    caught = {}

    def find(notes, low=None, path=None, *_):
        engine = sys._getframe(1).f_locals
        caught.update(notes=notes, low=low, sound=engine["alone"] or engine["guitar"], net=tuningfinder.load(path or tuningfinder.WEIGHTS))
        raise Enough
    usual, tuningfinder.find = tuningfinder.find, find
    try:
        models = run.unseen(held) if held is not None else run.models(song)
        run.analyze(song.id, {**{k: str(m) for k, m in models.items()}, "tuning_ear": "off"})
    except Enough:
        pass
    finally:
        tuningfinder.find = usual
    notes = sorted(caught["notes"], key=lambda n: (n["start"], n["pitch"]))
    rows = tuningfinder.table(notes)
    loud = tuningfinder.loudness(rows, caught["low"])
    low = np.zeros((len(rows), 11), np.float32)  # whose a low note is
    low[tuningfinder.among(rows)] = tuningfinder.signs(rows, loud)
    sound, rate = sf.read(caught["sound"], dtype="float32", always_2d=True)
    assert rate == overtones.RATE
    clips = stringnet.pictures(sound.mean(1), rows[:, 0], rows[:, 1], rows[:, 2].astype(int))
    finder = np.log(tuningfinder.chances(rows, caught["low"], caught["net"]) + 1e-12)
    return notes, dict(**clips, rows=rows, low=low, finder=finder)


def hear(song, held=None):
    track, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(track)
    if main is None or len(main.tuning) != 6 or tight < score.TIGHT:
        return f"{song.id}: no guitar with six strings that fits"
    notes, heard = measured(song, held)
    place = {id(n): i for i, n in enumerate(notes)}
    string = np.full(len(notes), -1)
    for note, ours in score.match(run.heard_when(song.id, fit), main.notes, notes):
        string[place[id(ours)]] = note.string
    folder = HEARD if held is None else HEARD / f"fold{fold(held)}"
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"{song.id}.part"
    with open(part, "wb") as f:
        np.savez(f, **heard, string=string, opens=score.opens(main), capo=main.capo, artist=song.artist)
    part.rename(part.with_suffix(".npz"))
    if held is not None and fold(song.artist) == fold(held):
        link = HEARD / part.name
        link.hardlink_to(part.with_suffix(".npz"))
        link.replace(link.with_suffix(".npz"))
    return f"{song.id}: {len(notes)} notes, {(string >= 0).sum()} the tab's"


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("songs", type=Path)
    ask.add_argument("--jobs", type=int, default=10)
    a = ask.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    wanted = set(a.songs.read_text().split())
    songs = [s for s in catalog.train_songs() if s.id in wanted]
    if not songs or wanted != {s.id for s in songs}:
        raise ValueError("Expected only admitted train songs")
    spawn = get_context("spawn")
    with spawn.Pool(a.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        for k in range(FOLDS):
            artist = held_artist(songs, k)
            for line in pool.starmap(hear, [(s, artist) for s in songs], chunksize=1):
                print(f"fold {k}: {line}", flush=True)


if __name__ == "__main__":
    main()
