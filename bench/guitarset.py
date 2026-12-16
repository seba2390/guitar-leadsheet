"""Unpack GuitarSet (Xi et al. 2018, CC BY 4.0) into benchmark tracks.

GuitarSet is 360 takes of real acoustic guitar (6 players, 5 styles: Bossa Nova,
Funk, Jazz, Rock, Singer-Songwriter), recorded with a hexaphonic pickup, so
every note is labelled with its string and fret. That makes it the ground truth
for chords, voicings and tablature, plus beats, meter, tempo and key.

    .venv/bin/python -m bench.guitarset            # unpack every shard in bench/data/guitarset

Shards come from the Hugging Face mirror `taohu/guitarset` (parquet, with the
original JAMS files and the microphone audio). Each track becomes
`bench/data/guitarset/tracks/<id>/{audio.wav, truth.json}`.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent / "data" / "guitarset"
TUNING = (40, 45, 50, 55, 59, 64)


def _rows(d):
    """JAMS data can be a list of records or a dict of columns."""
    if isinstance(d, dict):
        return [dict(zip(d.keys(), v)) for v in zip(*d.values())]
    return d


# Known annotation errors (https://github.com/marl/guitarset/issues/4 and /5):
# two takes' notes are late by a constant, one note is doubled.
NOTE_SHIFT = {"04_BN3-154-E_comp": -0.409, "04_Jazz1-200-B_comp": -0.309}


def fix_notes(tid, notes):
    shift = NOTE_SHIFT.get(tid, 0.0)
    out = [{**n, "start": n["start"] + shift, "end": n["end"] + shift} for n in notes]
    if tid == "02_Funk2-119-G_comp":  # the same note twice near 10.86 s: keep the longer
        dup = [n for n in out if abs(n["start"] - 10.86) < 0.05]
        for a in dup:
            for b in dup:
                if a is not b and a["string"] == b["string"] and a["pitch"] == b["pitch"] and \
                        a["end"] - a["start"] < b["end"] - b["start"] and a in out:
                    out.remove(a)
    return out


def truth_from_jams(jams: dict) -> dict:
    notes, chords, beats = [], [], []
    tempo = key = None
    chord_sets = []
    for a in jams["annotations"]:
        ns, data = a["namespace"], _rows(a["data"])
        if ns == "note_midi":
            string = int(a["annotation_metadata"]["data_source"])  # 0 = low E
            for n in data:
                midi = int(round(n["value"]))
                fret = midi - TUNING[string]
                notes.append({"start": n["time"], "end": n["time"] + n["duration"],
                              "pitch": midi, "string": string, "fret": fret})
        elif ns == "chord":
            chord_sets.append((a["annotation_metadata"].get("data_source") or "",
                               [(c["time"], c["time"] + c["duration"], c["value"]) for c in data]))
        elif ns == "beat_position":
            for b in data:
                v = b["value"]
                beats.append({"time": b["time"], "position": v["position"],
                              "measure": v["measure"], "num_beats": v["num_beats"],
                              "beat_units": v["beat_units"]})
        elif ns == "tempo":
            tempo = float(data[0]["value"])
        elif ns == "key_mode":
            key = data[0]["value"]
    instructed = next((c for src, c in chord_sets if not src), None)
    performed = next((c for src, c in chord_sets if src), None)
    notes.sort(key=lambda n: (n["start"], n["string"]))
    return {"tempo": tempo, "key": key, "beats": beats,
            "meter": beats[0]["num_beats"] if beats else None,
            "chords_instructed": instructed, "chords_performed": performed,
            "notes": notes}


def unpack(shard: Path, out: Path):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(shard)
    for g in range(pf.num_row_groups):
        table = pf.read_row_group(g, columns=["track_id", "style", "jams", "audio_mic"])
        for r in table.to_pylist():
            tid = r["track_id"]
            d = out / tid
            if (d / "truth.json").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            audio = r["audio_mic"]
            data, sr = sf.read(io.BytesIO(audio["bytes"]))
            sf.write(d / "audio.wav", data.astype(np.float32), sr)
            truth = truth_from_jams(json.loads(r["jams"]))
            truth["id"] = tid
            truth["notes"] = fix_notes(tid, truth["notes"])
            truth["style"] = tid.split("_")[1].rstrip("0123456789-ABCDEFGb#").split("-")[0]
            truth["take"] = "comp" if tid.endswith("comp") else "solo"
            truth["fixed"] = True
            (d / "truth.json").write_text(json.dumps(truth))
            print(tid, flush=True)


def main():
    shards = sorted(ROOT.glob("*.parquet"))
    if not shards:
        sys.exit(f"no parquet shards in {ROOT}")
    for s in shards:
        unpack(s, ROOT / "tracks")


if __name__ == "__main__":
    main()


def apply_fixes():
    """Apply fix_notes to truth files unpacked before the fixes (once: marks them)."""
    base = Path(__file__).resolve().parent / "data" / "guitarset" / "tracks"
    for tid in list(NOTE_SHIFT) + ["02_Funk2-119-G_comp"]:
        p = base / tid / "truth.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text())
        if t.get("fixed"):
            continue
        t["notes"] = fix_notes(tid, t["notes"])
        t["fixed"] = True
        p.write_text(json.dumps(t))
        print("fixed", tid)
