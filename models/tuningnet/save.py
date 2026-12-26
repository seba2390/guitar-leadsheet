"""Writes the tuning network as the app uses it: five listeners (low-note network, ear and judge), and how much what they say counts
next to the chromagram, today's finder and how usual each tuning is.

python -m models.tuningnet.save NAME       # leadsheet/data/tuningnet.pt, and the five that score the train songs

A listener of fold K never heard a fifth of the artists. The app asks all five; a train song is scored with the one that never heard
its artist, and with weights learned without that fifth too."""
import argparse
import json

import numpy as np
import torch

from benchmark import catalog
from leadsheet.guitar import tuningnet
from ..stringnet import data
from ..common.folds import FOLDS
from . import train, validation, vote

def parted(weights):
    """The weights of `validation.fitted`, by what they count"""
    weights = torch.from_numpy(np.asarray(weights, np.float32))
    judge, *clues, usual = weights.split([1, *tuningnet.CLUES.values(), 1])
    return dict(judge=judge[0].clone(), usual=usual[0].clone(), **{k: v.clone() for k, v in zip(tuningnet.CLUES, clues)})


def calibration(songs, folds, held):
    """App: out-of-fold votes. Fold k: only predictions from the k pipeline, and never on k's artists."""
    training, features = [], []
    for i, d in enumerate(songs):
        if d["fold"] == held:
            continue
        source = folds[d["fold"] if held is None else held]
        if source["ids"][i] != d["id"]:
            raise ValueError("Tuning calibration does not match the training set")
        training.append({**d, "finder": source["finder"][i]})
        features.append([source[name][i] for name in ("judge", *tuningnet.CLUES)])
    return parted(validation.fit_features(training, [np.stack(x) for x in zip(*features)]))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name")
    name = ask.parse_args().name
    listed = {s.id for s in catalog.train_songs()}
    songs, setup = [d for d in vote.songs() if d["id"] in listed], json.loads((train.RUNS / name / "setup.json").read_text())
    folds = []
    for k in range(FOLDS):
        with np.load(train.RUNS / name / f"calibration{k}.npz") as f:
            if f["ids"].tolist() != [d["id"] for d in songs]:
                raise ValueError(f"Wrong training songs for fold {k}")
            folds.append(dict(f))
    state = lambda run, k: torch.load(train.RUNS / run / f"fold{k}.pt", map_location="cpu")
    listeners = [dict(low=state("lownet", k), ear=state(setup["ear"], k), judge=state(name, k),
                      usual=torch.from_numpy(folds[k]["usual"].astype(np.float32))) for k in range(FOLDS)]
    for k in (None, *range(FOLDS)):
        counts = calibration(songs, folds, k)
        torch.save(dict(name=name, size=setup["size"], listeners=listeners if k is None else [listeners[k]], counts=counts),
                   tuningnet.WEIGHTS if k is None else catalog.DATA / f"tuningnet-fold{k}.pt")
    sources = {d["id"] for d in songs} | set(data.load("songs")[1]["song"])
    catalog.keep_learned("tuning_ear", [s for s in catalog.lessons() if s.id in sources])
    print(f"wrote {tuningnet.WEIGHTS}, {tuningnet.WEIGHTS.stat().st_size / 1e6:.0f} MB, learned from {len(songs)} songs")


if __name__ == "__main__":
    main()
