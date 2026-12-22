"""Run an engine over benchmark tracks and score it.

    .venv/bin/python -m bench.run --engine v2 --split dev            # GuitarSet players 00-02
    .venv/bin/python -m bench.run --engine v2 --split test --take comp
    .venv/bin/python -m bench.run --engine v2 --set songs            # the YouTube song set

Results: bench/results/<engine>-<set>-<split>.json, plus a table on stdout.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import metrics

BENCH = Path(__file__).resolve().parent
GS = BENCH / "data" / "guitarset" / "tracks"
SONGS = BENCH / "data" / "songs"


def gs_tracks(split, take):
    players = {"dev": {"00", "01", "02"}, "test": {"03", "04", "05"}, "all": None}[split]
    out = []
    for d in sorted(GS.iterdir()):
        p, rest = d.name.split("_", 1)
        if players and p not in players:
            continue
        if take != "all" and not d.name.endswith(take):
            continue
        out.append(d)
    return out


def _in_set(group, wanted):
    """"songs" is every song that may be tuned on; the held-out ones are scored apart."""
    return group == wanted or (wanted == "songs" and group != "heldout")


def evaluate_gs(truth, res):
    sc = {}
    if res.get("chords") is not None and truth["take"] == "comp":
        c = metrics.chord_scores(truth["chords_performed"], res["chords"])
        sc.update({f"chord_{k}": v for k, v in c.items()})
        ci = metrics.chord_scores(truth["chords_instructed"], res["chords"])
        sc["chord_majmin_leadsheet"] = ci["majmin"]
        sc["chord_root_leadsheet"] = ci["root"]
    rb = [b["time"] for b in truth["beats"]]
    rd = [b["time"] for b in truth["beats"] if b["position"] == 1]
    sc.update(metrics.beat_scores(rb, rd, res.get("beats", []), res.get("downbeats", [])))
    sc.update(metrics.tempo_scores(truth["tempo"], res.get("bpm", 0)))
    sc["meter_acc"] = float(res.get("meter") == truth["meter"])
    if truth["take"] == "comp":
        sc.update(metrics.key_scores(truth["key"], res.get("key", "C major")))
        if res.get("shapes"):
            gt = metrics.gt_shapes(truth["notes"], truth["chords_performed"])
            sc.update(metrics.voicing_scores(gt, res["shapes"]))
            held = metrics.gt_shapes(truth["notes"], truth["chords_performed"], min_share=0.25)
            sc.update({"held_" + k: v for k, v in metrics.voicing_scores(held, res["shapes"]).items()})
    if res.get("notes") is not None:
        sc.update(metrics.note_scores(truth["notes"], res["notes"]))
    if res.get("tab_oracle") is not None:
        sc.update(metrics.tab_oracle_scores(truth["notes"], res["tab_oracle"]))
    sc["seconds"] = res.get("seconds", float("nan"))
    return sc


def _job(args):
    engine, track, outroot, opts = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        from .engines import ENGINES
        truth = json.loads((track / "truth.json").read_text())
        out = outroot / track.name
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        res = ENGINES[engine](track, out, truth, opts)
        res.setdefault("seconds", time.time() - t0)
        if "take" not in truth:  # what a song's scores come from, to score again later
            keep = {k: res.get(k) for k in ("segments", "key", "bpm", "meter_label", "seconds")}
            keep["segments"] = [{k: s.get(k) for k in ("root", "quality", "start", "end", "beats")}
                                for s in keep["segments"] or []]
            (out / f"songres_{opts.get('_tag', 'last')}.json").write_text(json.dumps(keep))
        sc = evaluate_gs(truth, res) if "take" in truth else evaluate_song(truth, res)
        return track.name, sc, None
    except Exception:
        return track.name, None, traceback.format_exc()


def evaluate_song(truth, res):
    from .songs import score_song
    return score_song(truth, res)


def summarize(rows):
    keys = sorted({k for r in rows.values() if r for k in r})
    summary = {}
    for k in keys:
        vals = [r[k] for r in rows.values() if r and k in r and r[k] == r[k]]
        if vals:
            summary[k] = (float(np.mean(vals)), len(vals))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="v2")
    ap.add_argument("--set", default="guitarset", choices=["guitarset", "songs", "band", "acoustic", "wide", "heldout"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--take", default="comp", choices=["comp", "solo", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="", help="substring filter on track ids")
    ap.add_argument("--opt", action="append", default=[], help="engine option key=value")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true", help="ignore cached analysis outputs")
    args = ap.parse_args()
    opts = dict(o.split("=", 1) for o in args.opt)
    if args.fresh:
        opts["fresh"] = "1"
    if args.set == "guitarset":
        tracks = gs_tracks(args.split, args.take)
    else:
        tracks = sorted(d for d in SONGS.iterdir() if (d / "truth.json").exists()
                        and list(d.glob("download.*"))
                        and _in_set(json.loads((d / "truth.json").read_text()).get("set", "band"), args.set))
        if args.split in ("dev", "test"):
            # songs: a fixed half each, by name (decide on dev, report test)
            import hashlib
            half = {"dev": 0, "test": 1}[args.split]
            tracks = [t for t in tracks if int(hashlib.md5(t.name.encode()).hexdigest(), 16) % 2 == half]
    if args.only:
        tracks = [t for t in tracks if args.only in t.name]
    if args.limit:
        tracks = tracks[: args.limit]
    tag = args.tag or args.engine
    outroot = BENCH / "runs" / args.engine
    if opts.get("separation", "htdemucs") != "htdemucs":  # the guitar features differ
        outroot = BENCH / "runs" / f"{args.engine}-{opts['separation']}"
    jobs = [(args.engine, t, outroot, {**opts, "_tag": tag}) for t in tracks]
    rows = {}
    t0 = time.time()
    if args.jobs > 1:
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            for name, sc, err in pool.imap_unordered(_job, jobs):
                rows[name] = sc
                if err:
                    print(f"!! {name}\n{err}", file=sys.stderr)
    else:
        for j in jobs:
            name, sc, err = _job(j)
            rows[name] = sc
            if err:
                print(f"!! {name}\n{err}", file=sys.stderr)
    summary = summarize(rows)
    res_dir = BENCH / "results"
    res_dir.mkdir(exist_ok=True)
    name = f"{tag}-{args.set}-{args.split}-{args.take}"
    (res_dir / f"{name}.json").write_text(json.dumps({"summary": summary, "tracks": rows, "opts": opts}, indent=1))
    print(f"\n== {name}  ({len(tracks)} tracks, {time.time() - t0:.0f}s wall)")
    for k, (v, n) in summary.items():
        print(f"  {k:28s} {v:7.3f}   (n={n})")


if __name__ == "__main__":
    main()
