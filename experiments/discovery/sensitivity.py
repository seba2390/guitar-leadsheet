"""Train-only second seed, including ideal banks during fitting as a separate diagnostic."""
from time import perf_counter

import numpy as np

from experiments.attribution.train import read_rows, tensors, train
from experiments.attribution.replay import ROOT
from .enroll import prepare


if __name__ == "__main__":
    start = perf_counter()
    rows = read_rows()
    inputs = tensors(rows)
    blind, reference = prepare(rows)
    for name in ("blind1", "given1", "ideal1"):
        (ROOT / name).mkdir()
    for k in range(5):
        changed = blind.clone()
        for r in rows:
            if int(r["fold"]) == k and not r["mix"]:
                changed[r["span"]] = reference[r["span"]]
        for name, fp in (("blind1", blind), ("given1", changed), ("ideal1", reference)):
            for r, out in train(rows, inputs, fp, k, False, False, 1, 450):
                np.savez(ROOT / name / (r["song"] + ".npz"), logits=out, p=r["p"], t=r["t"],
                         fold=k, token=r["token"])
        print("fold", k, perf_counter() - start)
