"""Count the chord-shape patterns guitarists use, from GuitarSet's dev players (00-02).

    .venv/bin/python -m bench.learn_shapes

Writes leadsheet/data/shape_counts.json (patterns, not recordings: a few KB).
The test players (03-05) are never used, so benchmark scores on them stay honest.
"""
import json
from collections import Counter
from pathlib import Path

from bench import metrics
from bench.run import gs_tracks
from leadsheet.idioms import pattern_key

OUT = Path(__file__).resolve().parent.parent / "leadsheet" / "data" / "shape_counts.json"


def main():
    counts = Counter()
    for track in gs_tracks("dev", "all"):
        truth = json.loads((track / "truth.json").read_text())
        if truth["take"] != "comp":
            continue
        for s, e, lab, shape in metrics.gt_shapes(truth["notes"], truth["chords_performed"]):
            if sum(f is not None for f in shape) < 3:
                continue
            key = pattern_key(shape)
            if key:
                counts[key] += 1
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps([[[k[0], list(k[1])], v] for k, v in counts.most_common()]))
    print(f"{len(counts)} patterns from {sum(counts.values())} chords -> {OUT}")


if __name__ == "__main__":
    main()
