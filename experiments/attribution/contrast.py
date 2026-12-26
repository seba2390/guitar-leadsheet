"""Can timbre separate main and other matches within a song at matched pitch and level?"""
from collections import defaultdict

import numpy as np
from scipy.special import softmax

from .identity import affinity, encode
from .train import read_rows
from .replay import ROOT


def comparisons(row):
    x, p, y = row["x"], row["p"], row["y"][:, 0]
    own, other = np.flatnonzero(y == 2), np.flatnonzero(y == 1)
    if not len(other):
        return [], []
    level = np.log(np.maximum(.001, x[:, 1]))
    pairs = []
    used = set()
    for i in own:
        j = other[(p[other] == p[i]) & (abs(level[other] - level[i]) < .2)]
        if len(j):
            for k in j[np.argsort(abs(level[j] - level[i]))]:
                if k not in used:
                    used.add(k)
                    pairs.append((i, k))
                    break
    return np.array(pairs, int).reshape(-1, 2).T


if __name__ == "__main__":
    results = defaultdict(list)
    purity, counts = [], []
    for r in read_rows():
        if r["mix"] or not (r["y"][:, 0] == 2).any():
            continue
        a = r["anchor"]
        purity.append(np.mean(r["y"][a, 0] == 2))
        main, rival = comparisons(r)
        if len(main) < 10:
            continue
        counts.append(len(main))
        bank = encode(r)
        sim = affinity(*bank, tuple(x[a] for x in bank), "tone").cpu().numpy()
        values = {"top": sim[:, 0], "cross_pitch": sim[:, 3]}
        for mode in ("plain0", "tone0", "wrong0", "shuffle0", "ssl0", "seqssl0", "pair0"):
            with np.load(ROOT / mode / (r["song"] + ".npz")) as z:
                values[mode] = softmax(z["logits"][:, :3], 1)[:, 2]
        for name, value in values.items():
            results[name].append(.5 + .5 * np.sign(value[main] - value[rival]).mean())
    print("anchor match percentiles", np.percentile(purity, [0, 25, 50, 75, 100]))
    print(len(counts), "songs", sum(counts), "pairs")
    for name, means in results.items():
        print(name, np.mean(means))
