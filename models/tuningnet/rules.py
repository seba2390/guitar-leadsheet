"""What a hand and six strings allow, as numbers for each tuning.

Nothing sounds below the lowest open string, that string is often heard open, open strings ring, and every chord must be
playable: each note on a string of its own, the pressed ones within reach of four fingers. An open tuning allows chords no other
tuning does, and forbids others.

python -m models.tuningnet.rules --jobs 40     # how far the rules get on the tab's own notes, and on what the engine hears"""
import argparse
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from benchmark import catalog, score, tabs
from ..common.folds import FOLDS
from . import vote, ways

OPENS = vote.OPENS
TOGETHER = 0.04      # seconds within which notes make a chord
REACH, UP = 4, 20    # frets a hand spans, and how far up it goes
SIGNS = ("notes below", "lowest string open", "open strings", "chords that can't be played", "reach", "how far up", "strings open in chords",
         "chords only few can play")


@lru_cache(maxsize=None)
def grip(chord, opens):
    """The easiest way to play the pitches: (stretch, lowest fret pressed, open strings), None if no hand can."""
    best = [None]

    def go(i, used, frets):
        if i == len(chord):
            pressed = [f for f in frets if f]
            low, high = (min(pressed), max(pressed)) if pressed else (0, 0)
            fingers = len(pressed) - (pressed.count(low) - 1 if pressed else 0)       # one finger can hold down the lowest fret
            if fingers <= 4:
                cost = (high - low) + 0.15 * low + 0.3 * fingers
                if best[0] is None or cost < best[0][0]:
                    best[0] = (cost, high - low, low, frets.count(0))
            return
        for s in range(6):
            f = chord[i] - opens[s]
            if not used >> s & 1 and 0 <= f <= UP:
                pressed = [x for x in (*frets, f) if x]
                if not pressed or max(pressed) - min(pressed) <= REACH:
                    go(i + 1, used | 1 << s, (*frets, f))
    go(0, 0, ())
    return best[0]


def signs(start, pitch):
    """tunings x SIGNS, from notes in the order they come"""
    order = np.lexsort((pitch, start))
    start, pitch = start[order], pitch[order].astype(int)
    groups = np.split(pitch, np.flatnonzero(np.diff(start) > TOGETHER) + 1)
    chords = Counter(tuple(sorted(set(g.tolist()))) for g in groups)
    chords = {c: n for c, n in chords.items() if 2 <= len(c) <= 6}
    many, out = max(sum(chords.values()), 1), []
    ways = [[grip(c, tuple(int(x) for x in o)) for c in chords] for o in OPENS]
    count = np.array(list(chords.values()), float)
    can = np.array([[w is not None for w in row] for row in ways], bool).reshape(len(OPENS), -1)
    rare = 1 / np.maximum(can.mean(0), 1 / len(OPENS)) if len(count) else count
    for o, row, ok in zip(OPENS, ways, can):
        mean = lambda i: sum(n * w[i] for n, w in zip(count, row) if w) / max((count * ok).sum(), 1) if len(count) else 0.
        out.append([np.mean(pitch < o[0]), np.mean(pitch == o[0]), np.isin(pitch, o).mean(), (count * ~ok).sum() / many, mean(1), mean(2), mean(3),
                    (count * ok * np.log(rare)).sum() / many])
    out = np.array(out)
    out[:, :2] = np.log1p(200 * out[:, :2])
    out[:, 3] = np.sqrt(out[:, 3])
    return out


def of_song(d):
    main = tabs.main_guitar(tabs.read(catalog.tab_of(d["id"])))
    opens = score.opens(main)
    start, pitch = (np.array(x, float) for x in zip(*((n.start, opens[n.string] + n.fret) for n in main.notes)))
    rows, own = d["rows"], d["string"] >= 0
    sure = rows[:, 3] > .5
    return d["id"], {"the tab's notes": signs(start, pitch), "heard, only the tab's": signs(rows[own, 0], rows[own, 2]),
                     "heard, surer than half": signs(rows[sure, 0], rows[sure, 2]) if sure.sum() > 20 else signs(rows[:, 0], rows[:, 2])}


def fitted(x, at, usual, hold=1.):
    """Fit on these songs only, returning weights in the original units."""
    from scipy.optimize import minimize
    x = x - x.mean(1, keepdims=True)
    scale = x.std((0, 1)) + 1e-9
    x = x / scale
    me = np.arange(len(x))

    def loss(w):
        s = x @ w + usual
        s = s - np.logaddexp.reduce(s, 1)[:, None]
        p = np.exp(s)
        p[me, at] -= 1
        return -s[me, at].sum() + hold * (w @ w) / 2, np.einsum("nk,nkf->f", p, x) + hold * w
    return minimize(loss, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B").x / scale


def crossed(x, songs, usual, hold=1.):
    """The tuning each song gets from weights learned on the other folds"""
    folds = np.array([d["fold"] for d in songs])
    at = np.array([next((k for k, o in enumerate(ways.WAYS[:x.shape[1]]) if (o == d["opens"]).all()), -1) for d in songs])
    out, weights = np.zeros(x.shape[:2]), []
    for k in range(FOLDS):
        rows = (folds != k) & (at >= 0)
        w = fitted(x[rows], at[rows], usual[rows], hold)
        out[folds == k] = x[folds == k] @ w + usual[folds == k]
        weights.append(w)
    return out, np.mean(weights, 0)


def main():
    from leadsheet.guitar import tuningfinder
    from .train import kind
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--jobs", type=int, default=20)
    songs = vote.songs()
    small = [{k: d[k] for k in ("id", "rows", "string")} for d in songs]
    with Pool(ask.parse_args().jobs) as pool:
        made = dict(pool.imap_unordered(of_song, small))
    truth, kinds = [tuple(d["opens"]) for d in songs], np.array([kind(d["opens"]) for d in songs])
    old = np.array([d["finder"] for d in songs])

    def tell(what, says):
        order = np.argsort(-says, 1)
        ok = np.array([tuple(OPENS[k[0]]) == t for k, t in zip(order, truth)])
        three = sum(any(tuple(OPENS[i]) == t for i in k[:3]) for k, t in zip(order, truth))
        print(f"{what:40s} {ok.sum():3d} of {len(ok)}, in the first three {three:3d}   " + ", ".join(
            f"{k} {ok[kinds == k].sum()}/{(kinds == k).sum()}" for k in ("standard", "drop", "lower", "capo", "open", "unlisted")))
    tell("today's finder", old)
    usual = np.repeat(np.log(tuningfinder.USUAL)[None], len(songs), 0)
    for what in next(iter(made.values())):
        x = np.array([made[d["id"]][what] for d in songs])
        says, w = crossed(x, songs, usual)
        tell("rules on " + what, says)
        print("     " + ", ".join(f"{n} {v:+.1f}" for n, v in zip(SIGNS, w)))
        if what.endswith("half"):
            tell("... added to today's finder", crossed(x, songs, old)[0])


if __name__ == "__main__":
    main()
