"""Clips of GuitarSet, whose guitar had a pickup on each string, so that every string is certain. Clean acoustic guitar.

python -m benchmark.stringnet.guitarset FOLDER [--jobs 6]     # writes data/stringnet/guitarset.npz

FOLDER has a folder for each recording with its audio.wav (44.1 kHz) and truth.json: {"notes": [{start, end, pitch, string, fret}]}."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import clips, data, songs


def cut(folder):
    import soundfile as sf
    sound, rate = sf.read(folder / "audio.wav", dtype="float32", always_2d=True)
    assert rate == clips.RATE
    sound = sound.mean(1)
    notes = [n for n in json.loads((folder / "truth.json").read_text())["notes"] if n["end"] - n["start"] > 0.06]
    start, end, pitch = (np.array([n[k] for n in notes]) for k in ("start", "end", "pitch"))
    out = []
    for i, note in enumerate(notes):
        if not 0 <= note["fret"] <= songs.HIGHEST:
            continue
        with_it = np.minimum(end, min(end[i], start[i] + 0.15)) - np.maximum(start, start[i] - 0.02) > 0.04
        others = pitch[with_it & (pitch != pitch[i])]
        picture, envelope, known = clips.clip(sound, start[i], pitch[i])
        out.append({"song": folder.name, "P": picture, "M": envelope, "O": clips.overlap(pitch[i], others), "near": clips.neighbours(pitch[i], others),
                    "pitch": pitch[i], "string": note["string"], "n": len(others) + 1, "share": known["share"], "t": start[i]})
    return out


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("folder", type=Path)
    ask.add_argument("--jobs", type=int, default=6)
    a = ask.parse_args()
    with Pool(a.jobs) as pool:
        rows = [r for got in pool.imap(cut, sorted(a.folder.iterdir()), chunksize=2) for r in got]
    songs.save(data.FOLDER / "guitarset.npz", rows)
    print(len(rows), "clips; at once", np.bincount([r["n"] for r in rows]))


if __name__ == "__main__":
    main()
