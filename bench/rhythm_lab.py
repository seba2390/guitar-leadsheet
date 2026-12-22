"""Tempo and bar lines in isolation: decode every GuitarSet track once on a few
candidate beat grids (the tracker's, half and double tempo), with what each
grid's chords look like in each bar phase; then score choosing rules in seconds.

    python -m bench.rhythm_lab dump [jobs] [splits]   # bench/results/rhythm_lab.pkl
    python -m bench.rhythm_lab score key=value ...
"""
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench import metrics
from bench.run import _in_set, gs_tracks

OUT = Path(__file__).resolve().parent / "results" / "rhythm_lab.pkl"
RATIOS = (0.5, 2 / 3, 0.75, 1.0, 4 / 3, 1.5, 2.0)  # as leadsheet.meter.TEMPO_RATIOS, and 1


def _grid(net, duration, opts, params, ratio=1.0):
    from leadsheet import chords, meter
    rh = meter.track(net.act, opts)
    beats = np.asarray(rh["beats"])
    if len(beats) < 8:
        return None
    intervals = chords.beat_intervals(beats, duration)
    scores, nscore, feats = chords.beat_evidence(intervals, net.crf, net.chroma, net.guitar, params, net.lv)
    bpb = rh["beats_per_bar"]
    phases = []
    for phase in range(bpb):
        pos = [((i - phase) % bpb) + 1 for i in range(len(beats))]
        path, total = chords.viterbi(scores, nscore, pos, bpb, params, return_score=True)
        changes = [i for i in range(1, len(path)) if path[i] != path[i - 1]]
        on_bar = float(np.mean([pos[i] == 1 for i in changes])) if changes else 0.0
        phases.append((float(total), len(changes), on_bar))
    x = meter.grid_features(net.act, beats, net.guitar["notes"], phases, bpb, rh["bpm"], ratio)
    return {"beats": beats.tolist(), "bpb": bpb, "bpm": rh["bpm"], "meter": rh["meter"],
            "first_downbeat": rh["first_downbeat"], "x": x, "strength": rh["downbeat_strength"],
            "phases": [{"total": t, "changes": c, "on_bar": o} for t, c, o in phases],
            "n_beats": len(beats)}


def _dump_one(item):
    split, track = item
    from bench import engines
    from leadsheet import engine, pitch
    try:
        out = Path(__file__).resolve().parent / "runs" / "v2" / track.name
        out.mkdir(parents=True, exist_ok=True)
        if split == "songs":  # the mix for rhythm, the separated guitar for notes
            mix, wav = engines._song_audio(track, out, {})
        else:
            mix = wav = engines._audio(track)
        mix, wav, out, slower, _ = pitch.in_tune(mix, wav, out)
        net = engine.listen(mix, wav, out, {})
        duration = float(len(net.act) / 100.0)
        params = engine.chord_params({}, split == "songs")
        base = _grid(net, duration, {}, params)
        grids = {1.0: base}
        for r in RATIOS:
            if r == 1.0 or base is None:
                continue
            t = base["bpm"] * r
            if not 30 <= t <= 320:
                continue
            g = _grid(net, duration,
                      {"min_bpm": t * 0.9, "max_bpm": t * 1.1}, params, r)
            if g is not None:
                grids[r] = g
        truth = json.loads((track / "truth.json").read_text())
        if split == "songs":  # a tempo and meter from the sheet, no beat times
            return {"split": split, "name": track.name, "grids": grids, "ref_beats": [], "ref_down": [],
                    "tempo": float(truth["bpm"]) / slower, "meter": truth.get("meter")}
        return {"split": split, "name": track.name, "grids": grids,
                "ref_beats": [b["time"] * slower for b in truth["beats"]],
                "ref_down": [b["time"] * slower for b in truth["beats"] if b["position"] == 1],
                "tempo": truth["tempo"] / slower, "meter": truth["meter"]}
    except Exception as e:  # keep going
        print("!!", track.name, repr(e), flush=True)
        return None


def _tuning_songs():
    """The songs with a tempo on their sheet, without the held-out ones."""
    for t in sorted((Path(__file__).resolve().parent / "data" / "songs").glob("*")):
        if (t / "truth.json").exists():
            truth = json.loads((t / "truth.json").read_text())
            if truth.get("bpm") and _in_set(truth.get("set", "band"), "songs"):
                yield t


def dump(jobs=8, splits=("dev", "test", "songs")):
    """Decode `splits`; what the file holds of other splits is kept. (GuitarSet and
    the songs need different Beat This! weights: LEADSHEET_BEATS.)"""
    items = [(s, t) for s in splits for t in (_tuning_songs() if s == "songs" else gs_tracks(s, "comp"))]
    rows = [r for r in pickle.load(open(OUT, "rb")) if r["split"] not in splits] if OUT.exists() else []
    with Pool(jobs) as pool:
        rows += [r for r in pool.imap_unordered(_dump_one, items) if r]
    with open(OUT, "wb") as f:
        pickle.dump(rows, f)
    print(len(rows), "tracks")


def choose(row, o, model=None):
    """The grid and bar phase a rule picks: (ratio, phase)."""
    if model is not None:
        from leadsheet import meter
        if row["grids"][1.0]["meter"].endswith("/8"):  # as the engine: a compound beat stays
            return 1.0, int(np.argmax([p["total"] for p in row["grids"][1.0]["phases"]]))
        ok = [1.0] + list(model.get("ratios", meter.TEMPO_RATIOS))
        r = max((r for r, g in row["grids"].items() if g and any(abs(r - q) < 1e-6 for q in ok)),
                key=lambda r: meter.grid_score(model, row["grids"][r]["x"]))
        totals = [p["total"] for p in row["grids"][r]["phases"]]
        return r, int(np.argmax(totals))
    best = None
    for r, g in row["grids"].items():
        if g is None:
            continue
        if r != 1.0 and not o.get("tempo", 0):
            continue
        totals = np.array([p["total"] for p in g["phases"]])
        n = g["n_beats"]
        for ph, p in enumerate(g["phases"]):
            s = (p["total"] - totals.max()) / n  # harmony, per beat
            s += o.get("w_strength", 0.0) * p.get("strength", 0.0)
            s += o.get("w_onbar", 0.0) * p["on_bar"]
            if r != 1.0:
                # grids other than the tracker's need to win clearly
                s += o.get("w_mid", 0.0) * (g["mid"] - row["grids"][1.0]["mid"]) * (1 if r > 1 else -1)
                s -= o.get("off", 0.0)
            # a tempo prior: log-normal around a comfortable beat
            s -= o.get("w_prior", 0.0) * np.log(g["bpm"] / o.get("center", 110.0)) ** 2
            if best is None or s > best[0]:
                best = (s, r, ph)
    return best[1], best[2]


def _eval(row, r, ph):
    g = row["grids"][r]
    beats = np.asarray(g["beats"])
    pos = [((i - ph) % g["bpb"]) + 1 for i in range(len(beats))]
    down = beats[[p == 1 for p in pos]]
    sc = metrics.beat_scores(row["ref_beats"], row["ref_down"], beats, down) if row["ref_beats"] else {}
    sc.update(metrics.tempo_scores(row["tempo"], g["bpm"]))
    return sc


def score(o):
    by = {}
    for row in pickle.load(open(OUT, "rb")):
        if o.get("oracle"):  # the best grid and phase there is
            cands = [(r, ph) for r, g in row["grids"].items() if g and (r == 1.0 or o.get("tempo"))
                     for ph in range(g["bpb"])]
            r, ph = max(cands, key=lambda c: (_eval(row, *c)["downbeat_f"], _eval(row, *c)["beat_f"]))
        elif o.get("tracker"):  # madmom's own bar phase
            r, g = 1.0, row["grids"][1.0]
            ph = g["first_downbeat"] % g["bpb"]
        elif o.get("model"):  # the fitted chooser the engine uses
            from leadsheet import meter
            r, ph = choose(row, o, meter.tempo_model())
        else:
            r, ph = choose(row, o)
        g = row["grids"][r]
        beats = np.asarray(g["beats"])
        pos = [((i - ph) % g["bpb"]) + 1 for i in range(len(beats))]
        down = beats[[p == 1 for p in pos]]
        sc = metrics.beat_scores(row["ref_beats"], row["ref_down"], beats, down) if row["ref_beats"] else {}
        sc.update(metrics.tempo_scores(row["tempo"], g["bpm"]))
        for k, v in sc.items():
            by.setdefault(row["split"], {}).setdefault(k, []).append(v)
    return {s: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for s, d in by.items()}


def fit(C=1.0, splits=("dev", "songs"), ratios=(0.5, 2.0), w_songs=4.0):
    """Fit the grid chooser: leadsheet/data/tempo_choice.json. GuitarSet's tempos
    run fast (bossa, jazz); the songs with a tempo on their sheet, weighted up,
    teach it how slow pop is counted."""
    from sklearn.linear_model import LogisticRegression
    X, y, w = [], [], []
    for row in pickle.load(open(OUT, "rb")):
        if row["split"] not in splits:
            continue
        for r, g in row["grids"].items():
            if g and (r == 1.0 or any(abs(r - q) < 1e-6 for q in ratios)):
                X.append(g["x"])
                y.append(abs(g["bpm"] - row["tempo"]) <= 0.04 * row["tempo"])
                w.append(w_songs if row["split"] == "songs" else 1.0)
    X, y = np.asarray(X), np.asarray(y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit((X - mu) / sd, y, sample_weight=w)
    model = {"mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(),
             "intercept": float(m.intercept_[0]), "C": C, "ratios": list(ratios), "w_songs": w_songs,
             "splits": list(splits), "n": int(len(y))}
    f = Path(__file__).resolve().parents[1] / "leadsheet" / "data" / "tempo_choice.json"
    f.write_text(json.dumps(model, indent=1))
    print("wrote", f, len(y), "grids")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(splits=tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("dev", "songs"))
    elif sys.argv[1] == "dump":
        dump(int(sys.argv[2]) if len(sys.argv) > 2 else 8,
             tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("dev", "test", "songs"))
    else:
        opts = {k: float(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
        print(opts, score(opts))
