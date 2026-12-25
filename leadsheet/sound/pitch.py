"""Recordings that are off concert pitch (tape speed, a band tuned to itself).

The networks all assume A = 440 Hz. A recording 40 cents off lies almost halfway
between two notes, and one network then hears the semitone above where another hears
the one below. Such a recording is played back at a slightly different speed first, so
that it is in tune, and the times found are converted back afterwards.
"""
from pathlib import Path

import numpy as np

MIN_CENTS = 20  # closer than this the networks do as well without, and it may be chance


def cents_off(audio) -> int:
    """How far the recording is from A = 440 Hz: -50..50 cents."""
    import librosa
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    if not len(y) or not np.abs(y).max() > 1e-4:
        return 0
    # a few stretches across the recording are enough
    n = 30 * sr
    if len(y) > 4 * n:
        starts = np.linspace(0.1, 0.8, 4) * len(y)
        y = np.concatenate([y[int(a): int(a) + n] for a in starts])
    pitches, mags = librosa.piptrack(y=y, sr=sr, n_fft=4096, fmin=80, fmax=2000)
    strong = pitches > 0
    if not strong.any():
        return 0
    f, m = pitches[strong], mags[strong]
    keep = m >= np.median(m)
    # the mean direction on the circle of one semitone, by loudness
    angle = 2 * np.pi * (12 * np.log2(f[keep] / 440.0))
    z = np.sum(m[keep] * np.exp(1j * angle))
    return int(round(float(np.angle(z)) / (2 * np.pi) * 100))


def retune(audio, out, cents) -> Path:
    """The recording at the speed that puts it in tune; it lasts `speed(cents)` times as long."""
    import librosa
    import soundfile as sf
    out = Path(out)
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        y, sr = sf.read(str(audio), always_2d=True, dtype="float32")
        y = librosa.resample(y.T, orig_sr=sr, target_sr=sr * speed(cents), res_type="soxr_hq").T
        tmp = out.with_suffix(".part.wav")
        sf.write(str(tmp), y, sr)
        tmp.replace(out)
    return out


def speed(cents) -> float:
    """Sharp by `cents`: slowing down by this factor (above 1) brings it down to pitch."""
    return 2.0 ** (cents / 1200.0)


def in_tune(mix, guitar, out, cents=None):
    """(mix, guitar, folder for the networks' output, time factor), retuned if needed."""
    out = Path(out)
    saved = out / "cents.txt"
    if cents is None:
        cents = int(saved.read_text()) if saved.exists() else cents_off(mix)
        saved.write_text(str(cents))
    if abs(cents) < MIN_CENTS:
        return mix, guitar, out, 1.0, cents
    sub = out / f"retuned{cents:+d}"
    same = Path(mix).resolve() == Path(guitar).resolve()
    new_mix = retune(mix, sub / "mix.wav", cents)
    return new_mix, new_mix if same else retune(guitar, sub / "guitar.wav", cents), sub, speed(cents), cents


def original_times(res, factor):
    """The analysis of a retuned recording, with its times (and tempo) as in the original."""
    if factor == 1.0:
        return res
    meta = res["meta"]
    res["beats"] = [b / factor for b in res["beats"]]
    res["downbeats"] = [b / factor for b in res["downbeats"]]
    for x in res["segments"] + res["tab"] + res.get("heard", []):
        x["start"] /= factor
        x["end"] /= factor
    meta["duration"] /= factor
    meta["bpm"] = round(meta["bpm"] * factor, 1)
    for t in meta["tempo_alternatives"]:
        t["bpm"] = round(t["bpm"] * factor, 1)
    return res
