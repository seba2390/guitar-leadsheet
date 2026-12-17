"""Engines the benchmark can run. Each takes (track_dir, out_dir, truth, opts) and
returns a dict: beats, downbeats, bpm, meter, key ('Eb major'), chords
[(start, end, harte)], shapes [(start, end, shape)], notes [{start, end, pitch, string}]."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from . import metrics  # noqa: E402

MINORISH = ("Aeolian", "Dorian", "Phrygian", "Locrian")


def _audio(track: Path) -> Path:
    for name in ("audio.wav", "mix.wav"):
        if (track / name).exists():
            return track / name
    raise FileNotFoundError(track)


def v1(track, out, truth, opts):
    """The engine as it was in 0.1.1 (madmom + Basic Pitch, no source separation here)."""
    from bench.legacy_v1.__main__ import analyze

    if opts.get("fresh"):
        for f in out.glob("*.json"):
            f.unlink()
    if list(track.glob("download.*")):  # a song: separated like the 0.1.0 app did
        mix, guitar = _song_audio(track, out, opts)
    else:
        mix = guitar = _audio(track)
    meta, segments, vocab, pattern = analyze(mix, guitar, out, track.name)
    rh = json.loads((out / "rhythm.json").read_text())
    bpb = meta["beats_per_bar"]
    shift = meta["downbeat_shift_beats"]
    first = rh["beat_pos"].index(1) + shift
    beats = rh["beats"]
    downs = [b for i, b in enumerate(beats) if (i - first) % bpb == 0]
    tonal = meta["tonality"]
    mode = "minor" if any(m in tonal["mode"] for m in MINORISH) else "major"
    key = f"{metrics.PC[tonal['tonic']]} {mode}".replace("#", "#")
    chords = [(s["start"], s["end"], metrics.harte(s["root"], s["quality"], s["bass"])) for s in segments]
    shapes = [(s["start"], s["end"], s["shape"]) for s in segments]
    notes = json.loads((out / "notes.json").read_text())
    return {"beats": beats, "downbeats": downs, "bpm": meta["bpm"], "meter": bpb, "key": key,
            "chords": chords, "shapes": shapes, "notes": notes, "segments": segments,
            "meter_label": f"{bpb}/4"}


def _song_audio(track, out, opts):
    """A song from the songs set: decode the download and split off the voice."""
    from leadsheet import separate
    src = sorted(track.glob("download.*"))[0]
    mix = separate.extract_audio(src, track / "mix.wav")
    model = opts.get("separation", "htdemucs")
    if model == "none":
        return mix, mix
    stems = separate.separate(mix, track / "stems", device="auto", model=model)
    return mix, stems["guitar"]


def v2(track, out, truth, opts):
    from leadsheet import engine

    if list(track.glob("download.*")):
        mix, guitar = _song_audio(track, out, opts)
    else:
        mix = guitar = _audio(track)
    res = engine.analyze_audio(mix, guitar, out, title=track.name, options=opts, progress=lambda *_: None)
    view = engine.bench_view(res)
    view["segments"] = res["segments"]
    return view


ENGINES = {"v1": v1, "v2": v2}
