"""Mechanism checks. Every observation in this file comes from train."""
from collections import Counter

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .cache import catalog, data, tf, tn
from models.tuningnet import train

W = tn.WAYS


def summary(ds, name, rows, ways=W, details=False):
    ranks, kinds, outcomes, losses = [], Counter(), Counter(), []
    for d, r in zip(ds, rows):
        hit = (ways == d["truth"]).all(1)
        win = hit[r.argmax()]
        if hit.any():
            ranks.append(1 + (r > r[hit].max()).sum())
            losses.append(np.logaddexp.reduce(r) - r[hit].max())
        kinds[train.kind(d["truth"])] += int(win)
        outcomes[bool((W[d["full"].argmax()] == d["truth"]).all()), bool(win)] += 1
    print(f"{name:20}", [int(sum(np.array(ranks) <= k)) for k in (1, 2, 3, 5, 10)],
          f"+{outcomes[False,True]} -{outcomes[True,False]} nll {np.mean(losses):.2f}", dict(kinds) if details else "")


def auc(x, yes):
    n = yes.sum()
    return (rankdata(x)[yes].sum() - n * (n + 1) / 2) / (n * (~yes).sum())


def describe(ds):
    for k in ("finder", "before", "first", "full"):
        summary(ds, k, [d[k] for d in ds], details=True)
    for k, l in (("before", "first"), ("first", "full")):
        print(k, l, Counter(tuple(np.array_equal(W[d[n].argmax()], d["truth"]) for n in (k, l)) for d in ds))
    aucs, errors = [], []
    for d in ds:
        r, o, ref = d["rows"], d["truth"], d["ref"]
        p, w = r[:, 2].astype(int), r[:, 3]
        own = d["rows_labels"][:, 0] >= 0
        low = (p >= 28) & (p < 46)
        if d["aligned"] and min(sum(low & own), sum(low & ~own)) > 10:
            net = tf.load(catalog.DATA / f"tuning-fold{d['fold']}.npz")
            x = tf.told(d["signs"], net)
            h = d["whose"][:, 0]
            vals = [w, expit(x @ net["whose"]), h, w * h, expit(tf.told(d["signs"], net).clip(-3, 3) @ net["whose"])]
            aucs.append([auc(v[low], own[low]) for v in vals])
            errors.append([((v[low] - own[low])**2).mean() for v in vals])
        k = d["full"].argmax()
        if (W[k] == o).all():
            continue
        def name(i):
            return str(i) if i >= tn.KNOWN else tf.GUITARS[i][0] + str(tf.GUITARS[i][1])
        true = np.flatnonzero((W == o).all(1))
        m = int(ref[:, 2].min())
        hist = np.bincount(p, w**2, minlength=128)
        low5 = np.argsort(-hist[:48])[:4]
        print(d["sid"][:14], name(true[0]) if len(true) else "absent", "->", name(k),
              "rank", 1 + (d["full"] > d["full"][true[0]]).sum() if len(true) else "-",
              "min/ref/hit", m, sum(ref[:, 2] == m), sum((p == m) & own & (w > .28)),
              "open%", round(100 * (ref[:, 4] == 0).mean()), "below%", round(100 * hist[:m].sum()/hist.sum(), 1),
              "lows", " ".join(f"{i}/{hist[i]:.0f}" for i in low5), "aligned", d["aligned"])
    print("AUC, Brier on", len(aucs), "songs", np.mean(aucs, 0), np.mean(errors, 0))


if __name__ == "__main__":
    describe(data())
