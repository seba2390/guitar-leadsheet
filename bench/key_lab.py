"""Key finding in isolation: decode every track once, then score variants of
`harmony.tonality_v2` on the decoded chords in seconds.

    .venv/bin/python -m bench.key_lab dump  [jobs]   # bench/results/key_lab.pkl
    .venv/bin/python -m bench.key_lab score key=value ...
"""
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

from bench import metrics
from bench.run import gs_tracks

OUT = Path(__file__).resolve().parent / "results" / "key_lab.pkl"
SONGS = Path(__file__).resolve().parent / "data" / "songs"
PC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _items():
    for split in ("dev", "test"):
        for t in gs_tracks(split, "comp"):
            yield ("gs-" + split, t)
    for t in sorted(SONGS.iterdir()):
        if (t / "truth.json").exists() and list(t.glob("download.*")):
            yield ("songs", t)


def _truth_key(group, track):
    truth = json.loads((track / "truth.json").read_text())
    if group.startswith("gs"):
        return truth.get("key")
    from bench.songs import family, parse_chord
    p = parse_chord(truth.get("tonality") or "")
    if not p:
        return None
    r, q, _ = p
    return f"{PC[r]} {'minor' if family(q) == 'min' else 'major'}"


def _dump_one(item):
    group, track = item
    from bench import engines
    from leadsheet import engine, features
    try:
        out = Path(__file__).resolve().parent / "runs" / "v2" / track.name
        if group == "songs":
            mix, guitar = engines._song_audio(track, out, {})
        else:
            mix = guitar = engines._audio(track)
        res = engine.analyze_audio(mix, guitar, out, track.name, {}, progress=lambda *_: None)
        segs = [{k: s[k] for k in ("root", "quality", "beats", "start", "end")} for s in res["segments"]]
        keyp = features.key_probabilities(mix, out)
        return group, track.name, _truth_key(group, track), segs, keyp
    except Exception as e:  # keep going
        print("!!", track.name, e, flush=True)
        return None


def dump(jobs=8):
    with Pool(jobs) as pool:
        rows = [r for r in pool.imap_unordered(_dump_one, list(_items())) if r]
    with open(OUT, "wb") as f:
        pickle.dump(rows, f)
    print(len(rows), "tracks")


def score(opts):
    from leadsheet import harmony
    rows = pickle.load(open(OUT, "rb"))
    by = {}
    for group, name, truth, segs, keyp in rows:
        if not truth or not segs:
            continue
        t = harmony.tonality_v2(segs, keyp, **opts)
        mode = "minor" if any(m in t["mode"] for m in ("Aeolian", "Dorian", "Phrygian", "Locrian")) else "major"
        est = f"{PC[t['tonic']]} {mode}"
        sc = metrics.key_scores(truth, est)
        by.setdefault(group, []).append(sc["key_exact"])
    return {g: sum(v) / len(v) for g, v in by.items()}


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        opts = {k: float(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
        print(opts, {g: round(v, 3) for g, v in score(opts).items()})
