"""Tempo candidates: features of each candidate grid vs the truth (GuitarSet dev)."""
import json, sys
import numpy as np
from pathlib import Path
from bench.run import gs_tracks
from leadsheet import features, meter

RATIOS = [0.5, 2 / 3, 0.75, 1, 4 / 3, 1.5, 2]


def grid_feats(act, T):
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    dbn = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100, min_bpm=T * 0.88, max_bpm=T * 1.12)
    tr = dbn(act)
    if len(tr) < 4:
        return None
    beats = tr[:, 0]
    idx = np.clip(np.round(beats * 100).astype(int), 0, len(act) - 1)
    a = act[:, 0] + act[:, 1]
    peak = np.array([a[max(i - 3, 0): i + 4].max() for i in idx])
    # activation between beats (at half beat positions) - high means the grid is too slow
    mids = ((beats[:-1] + beats[1:]) / 2 * 100).astype(int)
    mid = np.array([a[max(i - 3, 0): i + 4].max() for i in mids])
    return {"T": 60 / np.median(np.diff(beats)), "peak": float(peak.mean()), "mid": float(mid.mean()),
            "beats": beats}


def chord_changes(logp, switch=4.0):
    """Change times of a simple Viterbi over madmom's 25 chord classes (10 fps)."""
    n, k = logp.shape
    delta = logp[0].copy()
    back = np.zeros((n, k), int)
    for i in range(1, n):
        best = delta.argmax()
        stay = delta
        sw = delta[best] - switch
        back[i] = np.where(sw > stay, best, np.arange(k))
        delta = np.maximum(stay, sw) + logp[i]
    path = [int(delta.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    path = path[::-1]
    return [i / 10 for i in range(1, n) if path[i] != path[i - 1]]


def regularity(changes, beats, bpb_opts=(3, 4)):
    beats = np.asarray(beats)
    ibi = np.median(np.diff(beats))
    if len(changes) < 2:
        return 0.0, 0.0
    idx = [int(np.argmin(np.abs(beats - c))) for c in changes]
    dist = [abs(beats[i] - c) / ibi for i, c in zip(idx, changes)]
    near = float(np.mean([np.exp(-(d / 0.18) ** 2) for d in dist]))
    best = 0
    for bpb in bpb_opts:
        for ph in range(bpb):
            on = np.mean([((i - ph) % bpb) == 0 or (bpb == 4 and (i - ph) % bpb == 2) for i in idx])
            best = max(best, on)
    return near, float(best)


def main():
    rows = []
    for t in gs_tracks(sys.argv[1] if len(sys.argv) > 1 else "dev", "comp"):
        truth = json.loads((t / "truth.json").read_text())
        act = features.downbeat_activations(Path("x"), Path("bench/runs/v2") / t.name)
        T0 = meter.track(act)["bpm"]
        changes = chord_changes(features.chord_potentials(Path("x"), Path("bench/runs/v2") / t.name))
        for r in RATIOS:
            T = T0 * r
            if not 45 <= T <= 240:
                continue
            g = grid_feats(act, T)
            if g is None:
                continue
            ok = abs(np.log(g["T"] / truth["tempo"])) < 0.04
            near, onbar = regularity(changes, g["beats"])
            rows.append({"track": t.name, "r": r, "T": g["T"], "peak": g["peak"], "mid": g["mid"], "ok": bool(ok),
                         "near": near, "onbar": onbar})
    Path("bench/results/tempo_lab.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
