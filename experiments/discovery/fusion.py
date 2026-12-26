"""Is an independent waveform reader useful as a witness, a proposer, or both?"""
import json
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

from benchmark import run, score, tabs
from experiments.attacks.replay import others, window
from experiments.attribution import audio
from experiments.attribution.replay import ROOT
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import features, pitch
from models.common.folds import FOLDS, fold
from .direct import device, listen, model, peaks_of
from .practice import down, FPS, PITCH


def additional(raw, peaks, speed):
    """The 100 ms exclusion is on the original recording clock."""
    t, p = (np.array([n[k] for n in peaks]) for k in ("start", "pitch"))
    distance = chooser._nearest(raw)(t, p)
    return [n for n, d in zip(peaks, distance) if d > .1 * speed + 1e-8]


def witness(notes, maps):
    t, p = (np.array([n[k] for n in notes]) for k in ("start", "pitch"))
    cols = []
    def piano(x):
        left = PITCH - 21
        return chooser._Map(np.pad(x, ((0, 0), (left, 88 - left - x.shape[1]))), FPS)
    for onset, frame in maps:
        attack, sustain = piano(onset), piano(frame)
        cols.extend(attack.most(t, p + d, 2) for d in (0, -12, 12, -19, 19))
        cols.extend(sustain.most(t + dt, p, 1) for dt in (-.1, .04, .15, .35))
    return np.column_stack(cols)


def prepare(song, net):
    sub, mix, alone, wide, cents = audio.paths(song)
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    raw = json.loads((ROOT / "first" / (song.id + ".json")).read_text())["raw"]
    direct = [listen(net, device(down(audio.read(path))), cents if speed == 1 else 0)
              for path in (mix, alone)]
    extra = additional(raw, peaks_of(direct[1], 1.), speed)
    maps = [x.cpu().numpy() for x in direct]
    for n in extra:
        n["amp"] = float(maps[1][0, round(n["start"] * FPS), n["pitch"] - PITCH])
    notes = raw + extra
    views = (features.guitar_notes(wide, sub)["all"], features.whole_band(wide, sub),
             *features.by_itself(alone, sub))
    fixed = audio.maps(notes, views)
    with np.load(ROOT / "real" / (song.id + ".npz")) as z:
        if not np.array_equal(fixed[:len(raw)], z["x"]) or z["fold"] != fold(song.artist):
            raise ValueError("Changed candidate features or fold")
        token = z["token"]
    tab, fit, tight = run.lined_up(song.id)
    y = np.full(len(notes), -1)
    if tight >= score.TIGHT:
        y = audio.labels(tab, fit, notes, speed)[:, 0]
    return dict(song=song, k=fold(song.artist), raw=raw, extra=extra, x=fixed,
                x2=np.column_stack([fixed, witness(notes, maps), np.arange(len(notes)) >= len(raw)]),
                y=y, token=token, speed=speed, tab=tab, fit=fit)


def fit(rows, k, direct):
    name = "x2" if direct else "x"
    train = [r for r in rows if r["k"] != k]
    def inputs(r):
        valid = r["y"] >= 0
        if not direct:
            valid[len(r["raw"]):] = False
        return r[name][valid], r["y"][valid]
    x, y = map(np.concatenate, zip(*(inputs(r) for r in train)))
    tree = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, early_stopping=False, random_state=17)
    tree.fit(x, y)
    for r in rows:
        if r["k"] == k:
            _, other, main = tree.predict_proba(r[name]).T
            r["direct" if direct else "fixed"] = main + .5 * other


def compare(r, dest):
    raw, extra = r["raw"], r["extra"]
    n = len(raw)
    orig = np.array([e["conf"] for e in raw])
    q = .5 * (orig + r["direct"][:n])
    same = q.copy()
    same[np.argsort(q, kind="stable")] = np.sort(orig)
    predictions = dict(control=.5 * (orig + r["fixed"][:n]), witness=q, density=same,
                       recovery=np.r_[orig, r["direct"][n:]], combined=np.r_[q, r["direct"][n:]],
                       union=np.r_[orig, np.ones(len(extra))])
    np.savez(dest / (r["song"].id + ".npz"), **predictions, extra=json.dumps(extra),
             token=r["token"], fold=r["k"], original=orig,
             t=[e["start"] for e in raw], p=[e["pitch"] for e in raw])
    if not (r["y"] >= 0).any():
        return
    tab, fit = r["tab"], r["fit"]
    main, played = tabs.main_guitar(tab).notes, others(tab)
    notes = [dict(e, start=e["start"]/r["speed"]) for e in raw + extra]
    def metrics(est):
        own = len(score.match(fit, main, est))
        p = len(score.match(fit, played, est)) / max(1, len(est))
        recall = own / len(main)
        return [p, recall, 2*p*recall/max(1e-8, p+recall), own/max(1, len(est)), 2*own/(len(est)+len(main))]
    result = {}
    for key, values in dict(base=orig, **predictions).items():
        selected = [notes[i] for i in np.flatnonzero(values > chooser.KEEP)]
        result[key] = metrics(window(tab, fit, selected))
    for key, values in (("all", predictions["union"]), ("selected", predictions["recovery"])):
        new = window(tab, fit, [notes[n+i] for i in np.flatnonzero(values[n:] > chooser.KEEP)])
        old = window(tab, fit, notes[:n])
        gain = len(score.match(fit, main, old + new)) - len(score.match(fit, main, old))
        result[key] = [len(new), gain, gain / max(1, len(new)), gain / len(main)]
    return result


def selection(song, name, raw):
    file = song.id + ".npz"
    with np.load(ROOT / "fusion" / file) as z, np.load(ROOT / "real" / file) as data:
        if (z["fold"] != fold(song.artist) or z["token"] != data["token"]
                or not np.array_equal(z["t"], [n["start"] for n in raw])
                or not np.array_equal(z["p"], [n["pitch"] for n in raw])
                or not np.array_equal(z["original"], [n["conf"] for n in raw])):
            raise ValueError("Changed fold, features or chooser output")
        values = z[name]
        pool = raw if len(values) == len(raw) else raw + json.loads(str(z["extra"]))
        out = [dict(n, conf=float(q)) for n, q in zip(pool, values, strict=True)]
    return sorted(out, key=lambda n: (n["start"], n["pitch"]))


if __name__ == "__main__":
    start = perf_counter()
    dest = ROOT / "fusion"
    dest.mkdir()
    # A single external-only reader for every row. Never stack a cross-fitted
    # reader trained on the outer artist into that artist's training set.
    net = model().eval()
    net.load_state_dict(torch.load(ROOT / "acoustic" / "0.pt", weights_only=True))
    rows = [prepare(song, net) for song in audio.roster()]
    print("prepared", len(rows), perf_counter()-start)
    for k in range(FOLDS):
        for direct in (False, True):
            fit(rows, k, direct)
    results = [v for r in rows if (v := compare(r, dest)) is not None]
    print(len(results), "notes P R F main P F")
    for key in results[0]:
        a = np.array([r[key] for r in results])
        if key in ("all", "selected"):
            print(key, "extras, net matches, mean yield and recall gain", a[:, :2].sum(0),
                  np.round(100*a[:, 2:].mean(0), 3))
        else:
            print(key, np.round(100*a.mean(0), 3))
    print("seconds", perf_counter()-start)
