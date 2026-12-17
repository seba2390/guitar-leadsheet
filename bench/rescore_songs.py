"""Score saved song outputs again (after a change to bench/songs.py's metrics),
without running the engine: bench/runs/<engine>/<song>/songres_<tag>.json.

    python -m bench.rescore_songs <engine> <tag>
"""
import json
import sys
from pathlib import Path

from bench.run import summarize
from bench.songs import score_song

BENCH = Path(__file__).resolve().parent


def main(engine, tag):
    rows = {}
    for f in sorted((BENCH / "runs" / engine).glob(f"*/songres_{tag}.json")):
        truth = BENCH / "data" / "songs" / f.parent.name / "truth.json"
        if truth.exists():
            rows[f.parent.name] = score_song(json.loads(truth.read_text()), json.loads(f.read_text()))
    print(f"== {engine} {tag} rescored ({len(rows)} songs)")
    for k, (v, n) in summarize(rows).items():
        print(f"  {k:28s} {v:7.3f}   (n={n})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
