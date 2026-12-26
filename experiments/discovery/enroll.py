"""Train-only intervention. Change the enrollment bank on held-out queries, never the fit."""
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from experiments.attribution.contrast import comparisons
from experiments.attribution.identity import encode, affinity
from experiments.attribution.train import read_rows, tensors, train
from experiments.attribution.replay import ROOT


def banks(row):
    x, y = row["x"], row["y"][:, 0]
    auto = row["anchor"]
    # Prefer strong sustained notes, one per second before taking seconds again.
    strength = np.maximum(x[:, 3], x[:, 15]) * np.maximum(x[:, 27], x[:, 39]) * np.maximum(x[:, 28], x[:, 40])
    hits = np.flatnonzero(y == 2)
    if not len(hits):
        return auto, auto
    ranked = hits[np.argsort(-strength[hits])]
    _, first = np.unique(row["t"][ranked].astype(int), return_index=True)
    order = np.r_[np.sort(first), np.setdiff1d(np.arange(len(hits)), first)]
    n = min(len(hits), len(auto))
    return auto[np.argsort(-strength[auto])[:n]], ranked[order[:n]]


def statistics(r, values):
    y = r["y"][:, 0]
    a, b = comparisons(r)
    out = {}
    for bank, sim in values.items():
        for key, keep in (("other", y > 0), ("all", y >= 0)):
            if len(np.unique(y[keep] == 2)) == 2:
                out[bank + "_" + key] = roc_auc_score(y[keep] == 2, sim[keep])
        if len(a) >= 10:
            out[bank + "_pairs"] = .5 + .5 * np.sign(sim[a] - sim[b]).mean()
    return out


def prepare(rows):
    results = defaultdict(list)
    fp, oracle = [], []
    for r in rows:
        t, p, z = encode(r)
        def compare(a):
            return affinity(t, p, z, (t[a], p[a], z[a]), "tone")
        blind = compare(r["anchor"])
        fp.append(blind)
        if r["mix"] or not (r["y"][:, 0] == 2).any():
            oracle.append(blind)
            continue
        a, b = banks(r)
        selected = compare(b)
        oracle.append(selected)
        random = np.random.default_rng(42).choice(len(t), len(a), replace=False)
        scores = {"auto": blind, "matched": compare(a), "reference": selected, "random": compare(random)}
        for col in (0, 3):
            values = {k: v[:, col].cpu().numpy() for k, v in scores.items()}
            for k, v in statistics(r, values).items():
                results[f"{col}_{k}"].append(v)
        results["purity"].append(np.mean(r["y"][a, 0] == 2))
        results["count"].append(len(a))
    for k, v in results.items():
        print(k, len(v), round(np.mean(v), 5))
    for col in (0, 3):
        for metric in ("pairs", "other", "all"):
            delta = np.subtract(results[f"{col}_reference_{metric}"], results[f"{col}_matched_{metric}"])
            print(col, metric, "wins", sum(delta > 0), "median", np.median(delta))
    return torch.cat(fp), torch.cat(oracle)


if __name__ == "__main__":
    start = perf_counter()
    rows = read_rows()
    inputs = tensors(rows)
    blind, reference = prepare(rows)
    print("seconds", perf_counter() - start)
    # train() standardizes only on nonheld real examples and draws no injected rows here.
    for name in ("automatic", "reference"):
        (ROOT / name).mkdir()
    for k in range(5):
        changed = blind.clone()
        for r in rows:
            if int(r["fold"]) == k and not r["mix"]:
                changed[r["span"]] = reference[r["span"]]
        for name, fp in (("automatic", blind), ("reference", changed)):
            for r, out in train(rows, inputs, fp, k, False, False, 0, 450):
                np.savez(ROOT / name / (r["song"] + ".npz"), logits=out, p=r["p"], t=r["t"],
                         fold=k, token=r["token"])
        print("fold", k, perf_counter() - start)
