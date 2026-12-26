"""Learn the weights of the app's key finder (leadsheet/harmony/keyfinder.py) from the train songs.

    python -m models.key.train            five-fold check, by artist: how often is the key right?
    python -m models.key.train --save     learn from all of them and write leadsheet/data/key.json

Run it after benchmark.run has heard the songs; validation and test songs are never opened.
"""
import argparse
import json
import multiprocessing

import numpy as np

from benchmark import catalog
from leadsheet.harmony import keyfinder
from ..common.folds import FOLDS, fold

CALM = 0.3  # keeps the weights small: there are few songs


def unseen(artist, data=catalog.DATA):
    """The weights of the five-fold check that were not learned from this artist."""
    return data / f"key-fold{fold(artist)}.json"


def look(song):
    """(the artist's fold, the song's clues, its key's place among the 24)."""
    from benchmark import run
    seen, real = [], keyfinder.find
    keyfinder.find = lambda segments, key_probs, notes, _=None: seen.append(keyfinder.clues(segments, key_probs, notes))
    try:
        run.analyze(song.id, {"chord_names": "rules", "tuning_ear": "off", "notes": "merged", "tempo_choice": "off",
                              "tuning": "standard", "capo": "0", "fretnet": "off"})
    finally:
        keyfinder.find = real
    tonic = catalog.PITCHES.index(catalog.pitch(song.key))
    return fold(song.artist), seen[0], tonic + 12 * song.key.endswith("minor")


def learn(songs):
    """One weight per clue, so that the right key of 24 comes out on top (multinomial logistic regression)."""
    from scipy.optimize import minimize
    x, y = np.stack([s[1] for s in songs]), np.array([s[2] for s in songs])
    size = x.reshape(-1, x.shape[2]).std(0) + 1e-6
    x = x / size

    def loss(w):
        s = x @ w
        s = s - s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        gap = p.copy()
        gap[np.arange(len(y)), y] -= 1
        return -np.log(p[np.arange(len(y)), y] + 1e-300).sum() + CALM * w @ w, np.einsum("sk,skc->c", gap, x) + 2 * CALM * w

    return minimize(loss, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B").x / size


def main():
    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    songs = [s for s in catalog.train_songs() if "key" not in s.unscored.split()
             and (run.folder(s.id) / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        found = pool.map(look, songs, chunksize=1)
    write = lambda file, w: file.write_text(json.dumps({"weights": [round(float(x), 5) for x in w]}) + "\n")
    if args.save:
        write(keyfinder.WEIGHTS, learn(found))
        catalog.keep_learned("key_weights", songs)
        return print(f"learned from {len(found)} songs, wrote", keyfinder.WEIGHTS)
    right = 0
    for k in range(FOLDS):
        w = learn([s for s in found if s[0] != k])
        right += sum(int(np.argmax(x @ w)) == y for f, x, y in found if f == k)
        write(catalog.DATA / f"key-fold{k}.json", w)  # for scoring the engine without having seen the artist
    print(f"right key, artists not learned from: {100 * right / len(found):.1f}% of {len(found)} songs")


if __name__ == "__main__":
    main()
