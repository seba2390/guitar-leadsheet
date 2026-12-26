"""Recheck an already title-filtered SynthTab archive in a fresh experiment workspace."""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from benchmark import catalog
from benchmark.admission.isolated import who
from experiments.clean import prepare
from models.common import synthtab
from models.common.folds import fold
from models.stringnet import data


def artist_key(name):
    return synthtab.plain(who(name))


def filter_archive(source):
    start = time.monotonic()
    artists = {artist_key(s.artist) for s in [*catalog.load(), *catalog.supplement()]}
    titles = synthtab.on_our_list()
    with source.open("rb") as f:
        archive = pickle.load(f)
    print("read", len(archive), time.monotonic()-start)
    def outside(name):
        artist = artist_key(name.split(" - ")[0])
        return (artist and not any(a and (a in artist or artist in a) for a in artists)
                and prepare.outside(name, titles))
    keep = [s for s in archive if outside(s[0])]
    print("kept", len(keep), time.monotonic()-start)
    with synthtab.FILE.open("xb") as f:
        pickle.dump(keep, f, protocol=4)
    (data.FOLDER / "synthtab.pkl").symlink_to(synthtab.FILE.resolve())
    standard = [g for _, tracks, _ in keep for g, by, opens in tracks if tuple(opens) == prepare.STANDARD and by == 0]
    rows = np.concatenate(standard)
    np.savez(data.FOLDER / "synthtab.npz", t=rows[:,0], pitch=rows[:,2].astype(int),
             string=rows[:,1].astype(int), at=np.cumsum([0]+list(map(len, standard[:-1]))))
    print("wrote", len(standard), len(rows), time.monotonic()-start)


def check():
    held = {who(s.artist) for s in catalog.load() if s.split != "train"}
    folds = {}
    for s in catalog.lessons():
        if who(s.artist) in held or folds.setdefault(who(s.artist), fold(s.artist)) != fold(s.artist):
            raise ValueError("Artist leakage")
    print("training artists", len(folds))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    check()
    filter_archive(args.archive)
