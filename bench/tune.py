"""Coordinate-descent tuning of engine options on the GuitarSet dev split.

    .venv/bin/python -m bench.tune
"""
import json
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
PY = sys.executable

GRID = {
    "change_down": [0.3, 0.6, 1.0],
    "change_mid": [0.9, 1.6, 2.4],
    "change_off": [2.2, 3.2, 4.5],
    "w_crf": [0.3, 0.55, 0.9],
    "w_notes": [1.4, 2.2, 3.2],
    "w_chroma": [0.4, 0.8, 1.3],
    "w_bass": [0.5, 0.9, 1.5],
    "outside": [0.8, 1.2, 1.7],
    "missing": [0.2, 0.35, 0.55],
    "w_prior": [0.6, 1.0, 1.5],
}


def objective(s):
    g = lambda k: s.get(k, [0])[0]
    return g("chord_root") + g("chord_majmin") + g("chord_sevenths") + 0.5 * g("chord_tetrads") + 0.5 * g("pitch_jaccard")


def run(opts):
    args = [PY, "-m", "bench.run", "--engine", "v2", "--split", "dev", "--jobs", "8", "--tag", "tune"]
    for k, v in opts.items():
        args += ["--opt", f"{k}={v}"]
    subprocess.run(args, capture_output=True, cwd=BENCH.parent)
    s = json.loads((BENCH / "results" / "tune-guitarset-dev-comp.json").read_text())["summary"]
    return objective(s), s


def main():
    cur = {k: v[1] for k, v in GRID.items()}
    best, _ = run(cur)
    print("start", round(best, 4), flush=True)
    for sweep in range(2):
        changed = False
        for k, vals in GRID.items():
            for v in vals:
                if v == cur[k]:
                    continue
                trial = {**cur, k: v}
                score, _ = run(trial)
                print(f"  {k}={v}: {score:.4f} (best {best:.4f})", flush=True)
                if score > best + 1e-4:
                    best, cur, changed = score, trial, True
        print("sweep", sweep, round(best, 4), json.dumps(cur), flush=True)
        if not changed:
            break
    (BENCH / "results" / "tuned_params.json").write_text(json.dumps({"params": cur, "objective": best}, indent=1))


if __name__ == "__main__":
    main()
