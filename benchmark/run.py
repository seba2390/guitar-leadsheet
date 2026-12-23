"""Run the engine on every song whose recording is confirmed, and score it against the tab.

    python -m benchmark.run --jobs 8                       # the usual settings
    python -m benchmark.run --set tuning --tag try --opt w_lv=3

The networks' outputs are kept in data/runs/<id>, so a second run only decides again (--fresh: listen
again too). Results: data/results/<tag>.json, one entry per song. Nothing here is committed."""
import argparse
import json
import multiprocessing
import os
import time
import traceback

import numpy as np

from . import align, catalog, recordings, score, tabs
from .scores import METRICS

RUNS, RESULTS = catalog.DATA / "runs", catalog.DATA / "results"


def lined_up(sid):
    """(the tab, its Fit to the recording, how tight that is). Worked out once."""
    tab, saved = tabs.read(catalog.tab_of(sid)), RUNS / sid / "fit.npz"
    if saved.exists():
        z = np.load(saved)
        return tab, align.Fit(z["tab"], z["audio"], *map(float, z["rest"][:4])), float(z["rest"][4])
    audio = recordings.audio_of(sid)
    fit, tight = align.refine(tab, audio, align.align(tab, audio))
    np.savez(saved, tab=fit.tab, audio=fit.audio, rest=[fit.pace, fit.match, fit.lead, fit.wobble, tight])
    return tab, fit, tight


def listen(sid, options):
    """What the app would make of the recording."""
    from leadsheet import engine, separate
    out = RUNS / sid
    mix = separate.extract_audio(recordings.audio_of(sid), out / "mix.wav")
    guitar = separate.separate(mix, out / "stems", device="auto")["guitar"]
    return engine.bench_view(engine.analyze_audio(mix, guitar, out, sid, options, progress=lambda *_: None))


def one(job):
    song, options = job
    start = time.time()
    try:
        (RUNS / song.id).mkdir(parents=True, exist_ok=True)
        tab, fit, tight = lined_up(song.id)
        result = listen(song.id, dict(options))
        got = score.score(song, tab, fit, tight, result)
        said = {k: result[k] for k in ("key", "bpm", "meter_label")}
        return song.id, {"scores": got, "said": said, "tight": tight, "seconds": time.time() - start}, None
    except Exception:
        return song.id, None, traceback.format_exc()


def average(rows, metric):
    v = [r["scores"][metric] for r in rows if metric in r["scores"]]
    return (100 * float(np.mean(v)), len(v)) if v else (None, 0)


def table(songs, results):
    """The scores of each set, as lines of text."""
    sets = {"all": songs, **{s: [x for x in songs if x.split == s] for s in catalog.SPLITS},
            **{m: [x for x in songs if x.meter_class == m] for m in catalog.METER_CLASSES}}
    sets = {k: [results[s.id] for s in v if s.id in results] for k, v in sets.items()}
    out = [f"{'':36s}" + "".join(f"{k:>15s}" for k in sets), f"{'songs':36s}" + "".join(f"{len(v):15d}" for v in sets.values())]
    for m, name in METRICS.items():
        cells = [average(v, m) for v in sets.values()]
        if cells[0][1]:
            out.append(f"{name:36s}" + "".join(f"{v:9.1f} ({n:3d})" if n else f"{'':15s}" for v, n in cells))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--set", choices=("all", *catalog.SPLITS), default="all")
    ap.add_argument("--only", default="", help="songs whose id has this in it")
    ap.add_argument("--tag", default="last")
    ap.add_argument("--opt", action="append", default=[], help="engine option key=value")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    rows = recordings.links()
    songs = [s for s in catalog.load() if rows.get(s.id, {}).get("confidence") == "confirmed" and s.traits == "file"
             and recordings.audio_of(s.id) and a.only in s.id and a.set in ("all", s.split)]
    options = {**dict(o.split("=", 1) for o in a.opt), **({"fresh": "1"} if a.fresh else {})}
    results, start = {}, time.time()
    with multiprocessing.get_context("spawn").Pool(a.jobs) as pool:
        for sid, got, error in pool.imap_unordered(one, [(s, options) for s in songs]):
            if error:
                print(f"!! {sid}\n{error}", flush=True)
            else:
                results[sid] = got
                print(f"{len(results)}/{len(songs)} {sid} {got['seconds']:.0f}s", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps({"options": options, "songs": results}, indent=1))
    print("\n".join(table(songs, results)), f"\n{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
