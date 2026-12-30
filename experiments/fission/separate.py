"""Stem Fission's own four stems of recordings the benchmark already prepared. Runs in stem-fission's environment, not the engine's.

python separate.py RUNS IDS NAME --model v1-Large --quality medium [--part 0/4]     # RUNS/<id>/fission/NAME/{vocals,drums,bass,other}.wav"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import soundfile as sf
import torch
from stem_fission import StemSeparator

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("ids", type=Path)
    ap.add_argument("name")
    ap.add_argument("--model", default="v1-Large")
    ap.add_argument("--quality", default="medium")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--weights", type=Path, required=True)
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    net = StemSeparator.from_pretrained(a.model, quality=a.quality, weights_dir=a.weights)
    for sid in a.ids.read_text().split()[i::n]:
        out = a.runs / sid / "fission" / a.name
        if (out / "stats.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        y, rate = sf.read(a.runs / sid / "mix.wav", dtype="float32", always_2d=True)
        start = perf_counter()
        stems = net.separate(torch.from_numpy(y.T.copy()), rate)
        took = perf_counter() - start
        for name, x in stems.items():
            if x.shape != y.T.shape or not torch.isfinite(x).all():
                raise ValueError(f"{sid} {name}")
            sf.write(out / f"{name}.wav", x.numpy().T, rate, subtype="FLOAT")
        stats = dict(seconds=took, audio=len(y) / rate, gib=torch.cuda.max_memory_allocated() / 2**30,
                     rms={k: float(x.square().mean().sqrt()) for k, x in stems.items()})
        (out / "stats.json").write_text(json.dumps(stats))
        print(sid, json.dumps(stats), flush=True)
