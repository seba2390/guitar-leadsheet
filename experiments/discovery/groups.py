"""Instrument discovery and cross-passage bootstrapping with fixed front ends."""
from collections import defaultdict
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans
import torch

from experiments.attribution.identity import affinity, encode
from experiments.attribution.train import read_rows
from experiments.attribution.replay import ROOT
from .enroll import statistics


def behavior(t, p, x):
    # Local polyphony, decay, inter-attack spacing and time to next strike of this pitch.
    lo, hi = np.searchsorted(t, t - .055), np.searchsorted(t, t + .055)
    order = np.lexsort((t, p))
    gap = np.ones(len(t))
    gap[order[:-1]] = np.where(np.diff(p[order]) == 0, np.minimum(1, np.diff(t[order])), 1.)
    return np.column_stack([np.minimum(hi - lo, 8) / 8, x[:, 2], gap,
                            np.minimum(1, np.diff(t, prepend=-1) * 5), x[:, 13] - x[:, 14]])


def discover(t, p, x, audio, z):
    # No instrument labels or fitted chooser. Partition each recording independently.
    temporal = behavior(t, p, x)
    pan = audio[:, 0, 2, 1:4].mean(1)
    groups = KMeans(8, n_init=4, random_state=17).fit_predict(
        np.column_stack([z, .25 * pan, .35 * temporal]))
    wide, stem = np.maximum(x[:, 3], x[:, 15]), np.maximum(x[:, 27], x[:, 39])
    strength = np.sqrt(stem * wide) * np.maximum(x[:, 28], x[:, 40])
    reachable = (p >= 36) & (p <= 84)
    rank = []
    for k in range(8):
        ix = groups == k
        attacked = np.flatnonzero(ix & (wide > .35))
        if not len(attacked):
            rank.append(0.)
            continue
        count = np.bincount((t[attacked] * 20).astype(int))
        plausible = np.mean(count[count > 0] <= 6)
        articulation = np.mean((x[attacked, 2] > .06) & (x[attacked, 2] < 1))
        rank.append(np.mean(strength[attacked]) * np.mean(reachable[attacked]) * plausible *
                    (.5 + .5 * articulation) * len(attacked) / (len(attacked) + 32))
    return groups, np.asarray(rank), strength * reachable


def remote(bank, ix):
    return affinity(*bank, tuple(a[ix] for a in bank), "tone")[:, 0].cpu().numpy()


def diverse(t, valid, score, limit, spacing=1.):
    chosen = np.flatnonzero(valid)
    order = chosen[np.argsort(-score[chosen], kind="stable")]
    _, ix = np.unique((t[order] / spacing).astype(int), return_index=True)
    return order[np.sort(ix)[:limit]]


def expand(bank, t, initial, eligible, strength, guarded, rounds=3):
    """Fixed seeds, bounded bank growth and zero updates on the query's own block."""
    # For every query, construct the entire expansion outside its block plus a six-second margin.
    block = (t / 24).astype(int)
    scores = np.zeros((rounds + 1, len(t)))
    history = []
    for b in np.unique(block):
        test = block == b
        train = (t < 24 * b - 6) | (t > 24 * (b + 1) + 6)
        ix = initial[train[initial]]
        seen = np.zeros(len(t), bool)
        seen[ix] = True
        for step in range(rounds + 1):
            sim = remote(bank, ix)
            scores[step, test] = sim[test]
            if step == rounds:
                break
            ok = ~seen & train & (sim > 0)
            if guarded:
                ok &= eligible
            add = diverse(t, ok, sim * (strength if guarded else 1.), max(1, len(initial) // 4), .5)
            seen[add] = True
            ix = np.r_[ix, add]
            history.append((step, add))
    return scores, history


def infer(t, p, x, audio, auto):
    """Return scores and diagnostic indices. No tab, pitch labels or alignment."""
    bank = encode(dict(t=t, p=p, audio=audio))
    groups, rank, strength = discover(t, p, x, audio.astype("f"), bank[-1].cpu().numpy())
    best = groups == rank.argmax()
    family = rank[groups] >= .6 * rank.max()
    cluster = diverse(t, best & (strength > .1), strength, len(auto))
    # Start with sections where several different attacks support one family.
    strong = family & (strength > .48)
    count = np.bincount((t // 4).astype(int), weights=strong)
    passage = count[(t // 4).astype(int)] >= 5
    initial = diverse(t, strong & passage, strength, len(auto))
    eligible = family & (strength > .25) & (x[:, 27] > .12) & (x[:, 39] > .12)
    values = dict(auto=remote(bank, auto), cluster=remote(bank, cluster), group=rank[groups])
    updates = {}
    for name, guard in (("free", False), ("guard", True)):
        scores, history = expand(bank, t, initial, eligible, strength, guard)
        for step, sim in enumerate(scores):
            values[name + str(step)] = sim
        updates[name] = history
    return values, updates, groups, rank, cluster, initial


if __name__ == "__main__":
    start = perf_counter()
    results = defaultdict(list)
    dest = ROOT / "groups"
    dest.mkdir()
    for r in read_rows():
        if r["mix"]:
            continue
        values, updates, groups, rank, cluster, initial = infer(
            r["t"], r["p"], r["x"], r["audio"], r["anchor"])
        np.savez(dest / (r["song"] + ".npz"), **values, groups=groups, rank=rank, cluster_ix=cluster,
                 initial=initial, auto_ix=r["anchor"], token=r["token"])
        y = r["y"][:, 0]
        if not (y == 2).any():
            continue
        for key, v in statistics(r, values).items():
            results[key].append(v)
        for name, ix in (("cluster", cluster), ("initial", initial), ("auto", r["anchor"])):
            results[name + "_n"].append(len(ix))
            if len(ix):
                results[name + "_purity"].append(np.mean(y[ix] == 2))
        for name, history in updates.items():
            for step in range(3):
                added = np.concatenate([ix for j, ix in history if j == step])
                if len(added):
                    results[name + str(step+1) + "_new"].append(np.mean(y[added] == 2))
        hit = np.bincount(groups[y == 2], minlength=8)
        size = np.bincount(groups, minlength=8)
        f = 2 * hit / (size + hit.sum())
        results["top_group_f"].append(f[rank.argmax()])
        results["oracle_group_f"].append(f.max())
    for name, a in results.items():
        print(name, len(a), round(np.mean(a), 5))
    print("seconds", perf_counter() - start, "peak MiB", torch.cuda.max_memory_allocated() / 2**20)
