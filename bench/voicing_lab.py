"""Voicing in isolation: true chord segments and roots, different pitch evidence.

    .venv/bin/python -m bench.voicing_lab [key=value ...]

Needs bench/runs/v2/<track>/feat_basicpitch.npz (run the v2 engine on the dev split first).
"""
import json
import sys
from pathlib import Path

import numpy as np

MIXW = 0.7

from bench import metrics
from bench.run import gs_tracks
from bench import basic_pitch
from leadsheet import chords, features, shapes

TUNING = metrics.TUNING


def gt_evidence(notes, s, e):
    ev = np.zeros(128, np.float32)
    for n in notes:
        ov = min(n["end"], e) - max(n["start"], s)
        if ov > 0:
            ev[n["pitch"]] += ov
    return ev / ev.max() if ev.max() > 0 else ev


def bp_evidence(bp, s, e, how, deharm):
    t = bp["times"]
    i0, i1 = np.searchsorted(t, [s, e])
    seg = bp["note"][i0:max(i1, i0 + 1)]
    if how == "mean":
        sal = seg.mean(0)
    elif how.startswith("p"):
        sal = np.percentile(seg, float(how[1:]), axis=0)
    elif how == "max":
        sal = seg.max(0)
    elif how == "mix":
        sal = np.percentile(seg, 75, axis=0)
        ev = np.zeros(88)
        for n in bp["notes"]:
            ov = min(n["end"], e) - max(n["start"], s)
            if ov > 0.02:
                ev[n["pitch"] - 21] += ov * n["amp"]
        w = float(MIXW)
        sal = (1 - w) * sal / max(sal.max(), 1e-6) + w * ev / max(ev.max(), 1e-6)
    elif how == "events":
        sal = np.zeros(88)
        for n in bp["notes"]:
            ov = min(n["end"], e) - max(n["start"], s)
            if ov > 0.02:
                sal[n["pitch"] - 21] += ov * n["amp"]
    return shapes.evidence_vector(sal, deharm)


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    how = opts.get("how", "mean")
    deharm = float(opts.get("deharm", 0))
    tau = float(opts.get("tau", 0.35))
    miss = float(opts.get("miss", 0.9))
    smooth = opts.get("smooth", "1") == "1"
    split = opts.get("split", "dev")
    for k in shapes.ERGO:  # prior weights, before the tables are built
        if k in opts:
            shapes.ERGO[k] = float(opts[k])
    global MIXW
    MIXW = opts.get("mixw", 0.7)
    tot = {"pitchset": 0, "pcset": 0, "shape_exact": 0, "string_acc": 0, "pitch_jaccard": 0, "n": 0}
    net = None
    if "fn" in opts:  # FretNet weights: its per-string hearing joins the shape score
        import torch
        from leadsheet import fretnet
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = fretnet.build().to(dev)
        net.load_state_dict(torch.load(opts["fn"], map_location=dev))
        net.eval()
    w_fret = float(opts.get("w_fret", 1.0))
    played = float(opts.get("played", 0.2))
    tracks = gs_tracks(split, "comp")
    if "players" in opts:
        tracks = [t for t in tracks if t.name.split("_")[0] in opts["players"].split(",")]
    for track in tracks:
        frets = None
        if net is not None:
            x = np.load(Path("bench/data/guitarset/cqt") / f"{track.name}.npy")
            with torch.no_grad():
                fo, _ = net(torch.from_numpy(x).unsqueeze(0).to(dev))
                frets = torch.softmax(fo, -1)[0].cpu().numpy()
        truth = json.loads((track / "truth.json").read_text())
        run = Path("bench/runs/v2") / track.name
        bp = basic_pitch.basic_pitch(Path("x"), run) if how != "gt" else None
        if how == "v1":
            bp = {"notes": json.loads((Path("bench/runs/v1") / track.name / "notes.json").read_text())}
        gt = metrics.gt_shapes(truth["notes"], truth["chords_performed"], float(opts.get("held", 0)))
        cands, segs = [], []
        for s, e, lab, shape in gt:
            if sum(f is not None for f in shape) < 2 or lab == "N":
                continue
            root = metrics.PC.index(lab.split(":")[0].replace("Db", "C#"))
            ev = gt_evidence(truth["notes"], s, e) if how == "gt" else (None if how == "v1" else bp_evidence(bp, s, e, how, deharm))
            low = [n["pitch"] for n in truth["notes"] if min(n["end"], e) - max(n["start"], s) > 0.05] if how == "gt" else None
            bass = min(low) if low else None
            if how not in ("gt", "v1"):
                from leadsheet.engine import _bass_note
                bass = _bass_note(bp["notes"], s, e)
            if how == "v1":
                from bench.legacy_v1 import harmony as h1, voicing as v1
                sn = h1.segment_notes(bp["notes"], s, e)
                pit = v1.pick_voicing_notes(sn)
                sh = v1.fingering(pit) if pit else None
                if sh is not None:
                    cands.append(sh)
                    segs.append((s, e, lab, shape))
                continue
            fll = None
            match = None
            if frets is not None:
                pr = fretnet.shape_probs(frets, s, e)
                fll = shapes.fret_loglik(pr, played) if pr is not None else None
                k = max(1, int(float(opts.get("run_share", 0.15)) * (e - s) * fretnet.FPS))
                match = fretnet.shape_runs(frets, s, e, k)
            idx, sc = shapes.candidates(ev, root, tau=tau, miss=miss, bass_pitch=bass, fret_ll=fll, w_fret=w_fret, match=match,
                                        match_bonus=float(opts.get("match", 0)),
                                        free=float(opts["free"]) if "free" in opts else None,
                                        heard=shapes.heard_pitches(bp["notes"], s, e) if bp else None,
                                        heard_bonus=float(opts.get("heard", 0)))
            if len(idx):
                cands.append((idx, sc))
                segs.append((s, e, lab, shape))
        if how == "v1":
            est = [(s, e, list(sh)) for (s, e, _, _), sh in zip(segs, cands)]
        else:
            chosen = shapes.smooth(cands) if smooth else [int(c[0][0]) for c in cands]
            est = [(s, e, shapes.shape_of(i)) for (s, e, _, _), i in zip(segs, chosen)]
        sc = metrics.voicing_scores(segs, est)
        if sc:
            for k in sc:
                tot[k] += sc[k]
            tot["n"] += 1
    n = tot.pop("n")
    print(opts, " ".join(f"{k}={v / n:.3f}" for k, v in tot.items()))


if __name__ == "__main__":
    main()
