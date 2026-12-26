"""Score the v0.1.3 engine on today's admitted recordings, without its old song-trained tempo chooser.

In a prepared, isolated benchmark workspace:
mkdir old13 && git archive v0.1.3 leadsheet | tar -x -C old13 --strip-components=1
python -m experiments.expanded.guard python -m experiments.neck.replay
"""
import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmark import catalog, recordings, run, score, scores


def measure(song):
    from old13 import engine

    start = time.monotonic()
    if song.split not in ("train", "validation") or recordings.links()[song.id]["confidence"] != "confirmed":
        raise ValueError("Expected a confirmed train or validation recording")
    if not recordings.audio_of(song.id):
        raise FileNotFoundError(song.id)
    tab, fit, tight = run.lined_up(song.id)
    cached = run.folder(song.id)
    mix, guitar = cached / "mix.wav", cached / "stems/htdemucs/mix/no_vocals.wav"
    if not mix.is_file() or not guitar.is_file():
        raise FileNotFoundError("Prepare the benchmark's default stems first")
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out / "cents.txt").write_text((cached / "cents.txt").read_text())
        for pattern in ("feat_*.npz", "retuned*/feat_*.npz", "retuned*/*.wav"):
            for path in cached.glob(pattern):
                dest = out / path.relative_to(cached)
                dest.parent.mkdir(exist_ok=True)
                dest.symlink_to(path.resolve())
        res = engine.analyze_audio(mix, guitar, out, song.id, {"tempo_choice": "off"}, progress=lambda *_: None)
    values = score.score(song, tab, fit, tight, score.view(res))
    if not values or not np.isfinite(list(values.values())).all():
        raise ValueError("Incomplete historical result")
    return song.id, {"scores": values, "seconds": time.monotonic() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    songs = {s.id: s for s in catalog.load() if s.split in ("train", "validation")}
    if args.profile:
        print(measure(catalog.train_songs()[0])[1]["seconds"], "seconds")
    else:
        path = run.RESULTS / "v013.json"
        if path.exists():
            raise FileExistsError(path)
        with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
            rows = dict(pool.map(measure, songs.values()))
        if rows.keys() != songs.keys() or not set(scores.songs()) <= rows.keys():
            raise ValueError("Incomplete comparison roster")
        path.write_text(json.dumps({"options": {"tempo_choice": "off"}, "songs": rows}))
        print("Scored", len(rows), "train and validation songs")
