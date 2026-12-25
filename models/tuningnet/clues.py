"""Every clue to the tuning that can be measured without a network, as numbers for each tuning, and what each is worth.

python -m models.tuningnet.clues --jobs 40       # each alone, and added to today's finder; five-fold by artist"""
import argparse
from multiprocessing import Pool

import numpy as np

from leadsheet.guitar import stretch
from leadsheet.guitar.tuning import STANDARD
from ..common.folds import FOLDS
from ..stringnet import data
from . import rules, vote, ways
from .spectra import FOLDER, HIGHEST, LOWEST, PER

OPENS = WAYS = ways.WAYS
PITCH = np.arange(LOWEST, HIGHEST)
SURE = .4


def by_pitch(values, pitches):
    """values of PITCH at any pitches, 0 outside"""
    i = np.asarray(pitches) - LOWEST
    return np.where((i >= 0) & (i < len(PITCH)), values[np.clip(i, 0, len(PITCH) - 1)], 0.)


def peaks(x):
    """pitches x moments: how far the in-tune line stands out as a peak, for each of the three sounds; 0 where it is none"""
    lines = x.reshape(3, len(PITCH), PER, -1)
    mid = lines[:, :, 1]
    beside = np.maximum(np.pad(lines[:, :-1, 1], ((0, 0), (1, 0), (0, 0))), np.pad(lines[:, 1:, 1], ((0, 0), (0, 1), (0, 0))))
    return np.where((mid > beside) & (mid >= lines[:, :, 0]) & (mid >= lines[:, :, 2]), mid, 0.)


def low_lines(x):
    """the lowest notes straight from the spectrum, without any note the engine wrote down"""
    p = peaks(x)
    out = []
    for own in (p[0], p[1]):
        for loud, over in ((.45, -9.), (.45, 0.), (.6, 0.), (.6, .1)):             # loud enough, and louder than the bass there
            often = np.log1p(1000 * ((own > loud) & (own > p[2] + over)).mean(1))
            low = np.array([often[:max(o[0] - LOWEST, 0)].mean() for o in OPENS])
            at = by_pitch(often, OPENS[:, 0])
            near = np.mean([by_pitch(often, OPENS[:, 0] + k) for k in (1, 2, 3, 4)], 0)
            under = np.mean([by_pitch(often, OPENS[:, 0] - k) for k in (1, 2, 3)], 0)
            out += [low, at, at - near, at - under]
    return np.stack(out, 1)


def histogram(d):
    """how often and how long in all each pitch sounds, on the open strings and beside them"""
    rows = d["rows"][d["rows"][:, 3] > SURE]
    rows = rows if len(rows) > 30 else d["rows"]
    out = []
    for weight in (np.ones(len(rows)), rows[:, 1] - rows[:, 0], rows[:, 3] ** 2):
        h = np.bincount(rows[:, 2].astype(int).clip(0, 127), weight, 128)[LOWEST:HIGHEST]
        h = np.sqrt(h / h.sum())
        smooth = np.convolve(h, np.ones(7) / 7, "same")
        out += [by_pitch(h, OPENS).mean(1), by_pitch(h - smooth, OPENS).mean(1), by_pitch(h - smooth, OPENS[:, 0]), by_pitch(h - smooth, OPENS[:, 1]),
                by_pitch(h - smooth, OPENS[:, 3:]).mean(1)]
    return np.stack(out, 1)


def rings(d, x, step, faster):
    """how long each pitch rings on after it was struck: seconds until its line has fallen 15 dB, next to pitches nearby"""
    rows = d["rows"][d["rows"][:, 3] > SURE]
    lines = x.reshape(3, len(PITCH), PER, -1)[0, :, 1]
    long, count = np.zeros(len(PITCH)), np.zeros(len(PITCH))
    far, every = np.zeros(len(PITCH)), []
    for start, _, pitch, _ in rows:
        i, a = int(pitch) - LOWEST, int(start / faster / step)
        if not 0 <= i < len(PITCH) or a + 8 >= lines.shape[1]:
            continue
        line = lines[i, a:a + 120]
        top = line[:8].max()
        down = np.flatnonzero(line[int(line[:8].argmax()):] < top - 15 / 80)
        s = min((down[0] if len(down) else 120) * step, 3.5)
        every.append((i, np.log(s + .1)))
    if len(every) < 30:
        return np.zeros((len(OPENS), 6))
    i, s = np.array([e[0] for e in every]), np.array([e[1] for e in every])
    line = np.polyfit(i, s, 2)                      # high notes die sooner anyway
    s = s - np.polyval(line, i)
    count = np.bincount(i, minlength=len(PITCH))
    long = np.bincount(i, s, len(PITCH)) / (count + 4)
    far = np.bincount(i, s > np.quantile(s, .8), len(PITCH)) / (count + 4)
    share = np.sqrt(count / count.sum())
    return np.stack([by_pitch(long, OPENS).mean(1), by_pitch(long * share, OPENS).sum(1), by_pitch(far * share, OPENS).sum(1), by_pitch(long, OPENS[:, 0]),
                     by_pitch(long, OPENS[:, 1]), by_pitch(long, OPENS[:, 3:]).mean(1)], 1)


def stiffness(d):
    """each clear note's curve: how well each amount of stretch explains its overtones"""
    k = np.flatnonzero((d["rows"][:, 3] > SURE) & (d["rows"][:, 2] >= 30) & (d["rows"][:, 2] < 80))
    x = stretch.curves(d["P"][k, 7].astype(np.float32), d["O"][k].astype(np.float32))
    sharp = x.max(1) - x.mean(1)
    return d["rows"][k, 2].astype(int), (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + .02), sharp


def on_strings(x, pitch, opens):
    """notes x 6 x KEPT: each note's curve moved back to the open string it would be on; and where it can be played"""
    fret = pitch[:, None] - opens
    can = (fret >= 0) & (fret <= 20)
    at = np.arange(stretch.KEPT)[None, None] + np.clip(fret, 0, 20)[..., None] * .5
    i = np.minimum(at.astype(int), stretch.STEPS - 2)
    part = np.clip(at - i, 0, 1)
    n = np.arange(len(x))[:, None, None]
    return (x[n, i] * (1 - part) + x[n, i + 1] * part) * can[..., None], can


def inharmonic(pitch, x, sharp, usual, near):
    """How well the notes' stretch fits six strings tuned like this: by what guitars' strings usually have (`usual`), and with
    this guitar's own strings, found by turns. `near`: how likely each fret is, before listening."""
    keep = np.argsort(-sharp)[:600]
    pitch, x, sharp = pitch[keep], x[keep], sharp[keep]
    out = []
    for opens in OPENS:
        y, can = on_strings(x, pitch, opens)
        prior = np.where(can, near[np.clip(pitch[:, None] - opens, 0, 20)], 1e-9)
        prior = prior / prior.sum(1, keepdims=True)
        some = can.any(1)
        weight = sharp * some
        if weight.sum() <= 0:
            out.append([0.] * 4)
            continue
        value = lambda fit: float((weight * np.log((prior * np.exp(2 * fit)).sum(1) + 1e-9)).sum() / weight.sum())
        fit = (y * usual).sum(2) / stretch.KEPT
        guess, own = prior * np.exp(2 * fit), None
        for _ in range(4):
            guess = guess / guess.sum(1, keepdims=True)
            w = guess * weight[:, None]
            own = ((w[..., None] * y).sum(0) + 6 * usual) / (w.sum(0)[:, None] + 6)
            fit = (y * own).sum(2) / stretch.KEPT
            guess = prior * np.exp(2 * fit)
        tilt = own.argmax(1)
        out.append([value((y * usual).sum(2) / stretch.KEPT), value(fit), -np.abs(np.diff(tilt[:4]) - np.diff(usual.argmax(1)[:4])).mean(), own.max(1).mean()])
    return np.array(out)


def chroma(x):
    """the twelve notes, octaves folded, counted from each tuning's lowest string"""
    lines = x.reshape(3, len(PITCH), PER, -1)[0, :, 1]
    c = np.zeros(12)
    np.add.at(c, PITCH % 12, (10 ** (lines * 2)).mean(1))
    c = c / c.sum() * 12
    return np.array([[*c[(o[0] + np.arange(12)) % 12], c[o % 12].mean(), c[sorted(set((o % 12).tolist()))].mean()] for o in OPENS])


def of_song(job):
    name, folder = job
    with np.load(vote.HEARD / f"{name}.npz") as f:
        d = {k: f[k] for k in ("rows", "P", "O", "opens", "string")}
    with np.load(folder / f"{name}.npz") as f:
        x, step, faster = f["x"].astype(np.float32), float(f["step"]), float(f["faster"])
    pitch, curves, sharp = stiffness(d)
    # what the tab's strings look like, for the other folds to know what is usual
    own = np.flatnonzero((d["rows"][:, 3] > SURE) & (d["rows"][:, 2] >= 30) & (d["rows"][:, 2] < 80))
    string = d["string"][own]
    y, can = on_strings(curves, pitch, d["opens"])
    template = np.array([np.r_[(y[k] * sharp[k, None, None])[:, s].sum(0), sharp[k].sum()] if (k := np.flatnonzero((string == s) & can[:, s])).size else np.zeros(stretch.KEPT + 1) for s in range(6)])
    return name, {"lowest notes in the raw CQT": low_lines(x), "pitch histogram": histogram(d), "how long pitches ring": rings(d, x, step, faster),
                  "chromagram": chroma(x)}, (pitch, curves.astype(np.float32), sharp), template


def _inharmonic(job):
    return inharmonic(*job)


def tell(what, x, songs, base, truth, kinds, before=None, hold=1.):
    """one line: right tunings, and how likely the right one is held to be"""
    says, _ = rules.crossed(x, songs, base, hold) if x is not None else (base, None)
    order = np.argsort(-says, 1)
    ok = np.array([tuple(WAYS[k[0]]) == t for k, t in zip(order, truth)])
    at = np.array([next((k for k, o in enumerate(WAYS[:says.shape[1]]) if tuple(o) == t), -1) for t in truth])
    logp = (says - np.logaddexp.reduce(says, 1)[:, None])[np.arange(len(at)), at]
    has = at >= 0
    diff = "" if before is None else (lambda d: f" ({d[has].mean():+.3f} ± {d[has].std() / np.sqrt(has.sum()):.3f}; +{(ok & ~before[0]).sum()} -{(before[0] & ~ok).sum()})")(logp - before[1])
    print(f"{what:42s} {ok.sum():3d} right, sureness {logp[has].mean():.3f}{diff}   " + ", ".join(f"{k} {ok[kinds == k].sum()}/{(kinds == k).sum()}" for k in ("standard", "drop", "lower", "capo", "open", "unlisted")), flush=True)
    return ok, logp


def main():
    from .train import kind
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--jobs", type=int, default=20)
    songs = vote.songs()
    songs = [{k: d[k] for k in ("id", "opens", "finder", "fold", "rows", "string")} for d in songs if (FOLDER / f"{d['id']}.npz").exists()]
    near = np.full(21, .02)
    for d in songs:
        f = d["rows"][:, 2].astype(int) - d["opens"][d["string"].clip(0)]
        near += np.bincount(f[(d["string"] >= 0) & (f >= 0) & (f <= 20)], minlength=21) / max((d["string"] >= 0).sum(), 1)
    near /= near.sum()
    with Pool(ask.parse_args().jobs) as pool:
        got = {n: (a, b, c) for n, a, b, c in pool.imap_unordered(of_song, [(d["id"], FOLDER) for d in songs])}
        usual = {}
        for k in range(FOLDS):
            t = sum(got[d["id"]][2] for d in songs if d["fold"] != k)
            usual[k] = t[:, :-1] / t[:, -1:]
        stiff = pool.map(_inharmonic, [(*got[d["id"]][1], usual[d["fold"]], near) for d in songs], chunksize=1)
    signs = {name: np.array([got[d["id"]][0][name] for d in songs]) for name in got[songs[0]["id"]][0]}
    signs["inharmonicity, usual strings"] = np.array(stiff)[:, :, :1]
    signs["inharmonicity, the song's own strings"] = np.array(stiff)[:, :, 1:]
    np.savez(data.FOLDER / "tuning-clues.npz", ids=[d["id"] for d in songs], **{k.replace(" ", "_"): v for k, v in signs.items()})
    signs["all of these"] = np.concatenate(list(signs.values()), 2)
    truth, kinds = [tuple(d["opens"]) for d in songs], np.array([kind(d["opens"]) for d in songs])
    usually = np.repeat(ways.USUAL[None], len(songs), 0)
    old = np.array([ways.finder(d["finder"]) for d in songs])
    print("--- alone")
    tell("nothing: how usual each tuning is", None, songs, usually, truth, kinds)
    for name, x in signs.items():
        tell(name, x, songs, usually, truth, kinds)
    print("--- added to today's finder")
    before = tell("today's finder", None, songs, old, truth, kinds)
    for name, x in signs.items():
        tell("+ " + name, x, songs, old, truth, kinds, before)


if __name__ == "__main__":
    main()
