"""Notes made from the physics of strings, so that the string is certain and every kind of guitar comes up: string sets from
light to heavy, steel, wound and nylon, tunings, where a string is picked and heard, amplifiers from clean to distorted,
rooms, and what a separator leaves behind.

python -m benchmark.stringnet.made CHORDS [--seed 1] [--jobs 8]     # writes data/stringnet/made.npz"""
import argparse
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

from . import clips, data, songs

RATE = clips.RATE
STANDARD = np.array([40, 45, 50, 55, 59, 64])
INCH = 0.0254
MANY = (0.22, 0.2, 0.18, 0.16, 0.12, 0.12)  # how often one, two, ... six notes sound at once
# Thicknesses in thousandths of an inch, from the high e, and how many are plain wire
ELECTRIC = [((9, 11, 16, 24, 32, 42), 3), ((10, 13, 17, 26, 36, 46), 3), ((9.5, 11.5, 16, 24, 34, 44), 3), ((11, 14, 18, 28, 38, 49), 3),
            ((10, 13, 17, 30, 42, 52), 3), ((12, 16, 20, 32, 42, 54), 3), ((12, 16, 24, 32, 42, 52), 2), ((8, 10, 15, 21, 30, 38), 3),
            ((11, 15, 22, 30, 40, 50), 2)]
ACOUSTIC = [((10, 14, 23, 30, 39, 47), 2), ((11, 15, 22, 32, 42, 52), 2), ((12, 16, 24, 32, 42, 53), 2), ((13, 17, 26, 35, 45, 56), 2),
            ((12, 16, 25, 32, 42, 54), 2)]
TUNINGS = [(0.10, (-2, 0, 0, 0, 0, 0)), (0.03, (-2, 0, 0, 0, -2, -2)), (0.03, (-2, -2, 0, 0, 0, -2)), (0.02, (-2, 0, 0, -1, -2, -2))]
STEEL, YOUNG, NYLON = 7850, 2.02e11, 1140  # density, stiffness, density


def guitar(rng, standard=False):
    """A guitar: its open strings and what decides how each of them sounds."""
    kind = str(rng.choice(["electric", "acoustic", "nylon"], p=[0.68, 0.25, 0.07]))
    opens = STANDARD.copy()
    if not standard:
        opens = opens + int(rng.choice([0, 0, 0, 0, 0, -1, -1, -2, -2, -3, -4, -5, 1]))
        odds = rng.random()
        for share, change in TUNINGS:
            if odds < share:
                opens = opens + np.array(change)
                break
            odds -= share
    length = rng.uniform(0.622 if kind == "electric" else 0.628, 0.652)
    if kind == "nylon":
        thick = np.array([1.02, 0.82, 0.71]) * 1e-3
        weight = np.r_[rng.normal([6.5, 3.7, 2.0], [0.4, 0.25, 0.12]) * 1e-3, NYLON * np.pi * thick ** 2 / 4]
        stiff = np.r_[rng.uniform(0.15, 0.5, 3) * 1e-5, 4.5e9 * np.pi * thick ** 4 / 64] * rng.uniform(0.8, 1.3)
        wound = np.arange(6) < 3
    else:
        sets = ELECTRIC if kind == "electric" else ACOUSTIC
        gauges, plain = sets[rng.integers(len(sets))]
        thick, wound = np.array(gauges[::-1]) * 1e-3 * INCH, np.arange(6) < 6 - plain
        share = np.where(thick > 0.9e-3, rng.uniform(0.355, 0.42), np.where(thick > 0.7e-3, rng.uniform(0.41, 0.48), rng.uniform(0.5, 0.58)))
        core = np.where(wound, thick * share, thick)
        wrap = rng.uniform(8200, 8900) * np.pi * (thick ** 2 - core ** 2) / 4 * rng.uniform(0.74, 0.82)
        weight = STEEL * np.pi * core ** 2 / 4 + np.where(wound, wrap, 0)
        stiff = YOUNG * np.pi * core ** 4 / 64 * np.where(wound, rng.uniform(1.0, 1.35), 1)
    tension = (2 * length * clips.hertz(opens)) ** 2 * weight
    stretch = np.pi ** 2 * stiff / (tension * length ** 2) * rng.normal(1, 0.05, 6).clip(0.8, 1.2)
    return {"kind": kind, "open": opens, "length": length, "stretch": stretch, "wound": wound, "pick": rng.uniform(0.03, 0.2),
            "pickups": [rng.uniform(0.03, 0.07), rng.uniform(0.08, 0.17)][:1 + int(rng.random() < 0.5)], "both": rng.uniform(0.2, 1),
            "fade": rng.uniform(0.4, 2.5), "fade_high": 10 ** rng.uniform(-7.6, -6.2), "soft": rng.uniform(0, 1.1), "off": rng.normal(0, 7),
            "body": [(rng.uniform(90, 400), rng.uniform(3, 15), rng.uniform(0, 10)) for _ in range(5)]}


def note(g, string, fret, samples, at, rng):
    """(sound, its pitch) of a string picked at sample `at`."""
    midi = g["open"][string] + fret
    base = clips.hertz(midi + (g["off"] + rng.normal(0, 4)) / 100)
    length, stretch = g["length"] * 2 ** (-fret / 12), g["stretch"][string] * 2 ** (fret / 6)
    k = np.arange(1, int(min(70, 15000 / base)) + 1)
    freq = k * base * np.sqrt((1 + stretch * k * k) / (1 + stretch))
    freq, k = freq[freq < 15500], k[freq < 15500]
    loud = np.abs(np.sin(np.pi * k * min(g["pick"] * rng.uniform(0.8, 1.25) / length, 0.5))) / k ** (0.35 + g["soft"] * rng.uniform(0.7, 1.2))
    if g["kind"] == "electric":
        first, *second = g["pickups"]
        picked = np.sin(np.pi * k * min(first / length, 0.5))
        for p in second:
            picked = picked + g["both"] * np.sin(np.pi * k * min(p / length, 0.5))
        loud = loud * np.abs(picked) + 1e-4
    else:
        rings = sum(h / (1 + ((freq - c) / (w * 8)) ** 2) for c, w, h in g["body"])
        loud = loud * 10 ** ((rings + np.interp(np.log(freq), np.linspace(4, 10, 12), rng.normal(0, 4, 12))) / 20)
    fade = g["fade"] * (1.5 if fret else 1) * rng.uniform(0.7, 1.5)
    fade = fade + g["fade_high"] * freq ** 2 * (1.6 if g["wound"][string] else 1) * rng.uniform(0.7, 1.4)
    if rng.random() < 0.12:  # damped by the palm
        fade = fade + rng.uniform(5, 25) + freq * rng.uniform(0, 0.02)
    t = np.arange(samples - at) / RATE
    bend = rng.uniform(0, 9) * np.exp(-t / rng.uniform(0.03, 0.12))
    if rng.random() < 0.15:
        bend = bend + rng.uniform(4, 35) * (1 - np.cos(2 * np.pi * rng.uniform(4, 7) * t)) / 2 * np.minimum(t / 0.15, 1)
    turn, x = 2 * np.pi * np.cumsum(2 ** (bend / 1200)) / RATE, np.zeros(len(t))
    for f, a, d, w, p in zip(freq, loud, fade, rng.uniform(0, 0.3, len(k)), rng.uniform(0, 6.28, len(k))):
        x += a * np.exp(-d * t) * (1 + w * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t + p)) * np.sin(f * turn + p * (rng.random() < 0.5))
    x *= np.minimum(t / rng.uniform(0.0005, 0.004), 1)
    pick = int(rng.uniform(0.002, 0.012) * RATE)
    x[:pick] += rng.normal(0, 1, pick) * np.hanning(2 * pick)[pick:] * np.abs(x).max() * rng.uniform(0, 0.5)
    out = np.zeros(samples)
    out[at:] = x / (np.sqrt(np.mean(x[:4000] ** 2)) + 1e-9)
    return out, int(midi)


def grip(g, rng):
    """Strings and frets that one hand can hold."""
    many = int(rng.choice(6, p=MANY)) + 1
    while True:
        on, low = np.sort(rng.choice(6, many, replace=False)), int(rng.integers(0, 17))
        frets = low + rng.integers(0, 5, many)
        if rng.random() < 0.35:
            frets = np.where(rng.random(many) < 0.4, 0, frets)
        if len({int(p) for p in g["open"][on] + frets}) == many and frets.max() <= songs.HIGHEST:
            return on, frets


def separated(x, rng):
    """With the holes a separator leaves."""
    size = 1024
    padded, window = np.pad(x, size), np.hanning(size)
    starts = range(0, len(padded) - size, size // 4)
    spec = np.array([np.fft.rfft(padded[i:i + size] * window) for i in starts])
    loud = np.abs(spec)
    spec = spec * (loud / (loud + np.median(loud, 1, keepdims=True) * rng.uniform(0, 3) + 1e-9))
    holes = rng.random((len(spec) // 4 + 1, 33)).repeat(4, 0)[:len(spec)].repeat(16, 1)[:, :size // 2 + 1] > rng.uniform(0, 0.12)
    out = np.zeros(len(padded))
    for i, line in zip(starts, spec * holes):
        out[i:i + size] += np.fft.irfft(line) * window
    return out[size:size + len(x)] / 1.5


def chords(seed):
    """The clips of eight chords of one guitar."""
    rng = np.random.default_rng(seed)
    g, out, samples, at = guitar(rng), [], int(0.62 * RATE), int(0.16 * RATE)
    drive = int(rng.choice(4, p=[0.4, 0.2, 0.2, 0.2])) if g["kind"] == "electric" else 0
    gain = [0, rng.uniform(0.3, 1), rng.uniform(1, 5), rng.uniform(5, 40)][drive]
    before = butter(1, [rng.uniform(60, 250), rng.uniform(2500, 9000)], "band", fs=RATE)
    after = butter(3 if drive > 1 else 1, rng.uniform(3500, 7000) if drive > 1 else rng.uniform(5000, 14000), "low", fs=RATE)
    room = rng.normal(0, 1, int(rng.uniform(0.05, 0.4) * RATE))
    room *= np.exp(-np.arange(len(room)) / RATE / rng.uniform(0.02, 0.12))
    room /= np.sqrt((room ** 2).sum())
    wet = rng.uniform(0, 0.45) * (rng.random() < 0.7)
    for _ in range(8):
        on, frets = grip(g, rng)
        together, x, pitches = rng.random() < 0.65, np.zeros(samples), []
        for j, (s, f) in enumerate(zip(on, frets)):
            early = 0 if together or j == 0 else rng.integers(0, at)
            y, midi = note(g, s, f, samples, at - early + int(rng.uniform(0, 0.02) * RATE * (j > 0)), rng)
            x += y * 10 ** (rng.normal(0, 4) / 20) * (0.6 if early else 1)
            pitches.append(midi)
        if rng.random() < 0.5:  # the note before, dying away
            y, _ = note(g, rng.integers(6), int(rng.integers(0, 16)), samples, 0, rng)
            since = np.arange(samples) - at
            x += y * rng.uniform(0, 0.5) * np.where(since < 0, 1, np.exp(-since / RATE / rng.uniform(0.003, 0.05)))
        if drive:
            x = lfilter(*before, x) * 0.6 + x * 0.4
            x = np.tanh(gain * x + rng.uniform(0, 0.3) * (drive > 1)) / np.tanh(gain)
            x = x - x.mean()
        x = lfilter(*after, x)
        if wet:
            x = x + wet * fftconvolve(x, room)[:samples]
        hiss = rng.normal(0, 1, samples)
        hum = lfilter([1], [1, -0.998], hiss)
        noise = hum / (hum.std() + 1e-9) * rng.uniform(0, 1) + rng.normal(0, 1, samples) * rng.uniform(0, 0.5)
        x = x / (np.sqrt(np.mean(x[at:at + 8000] ** 2)) + 1e-9) + noise * 10 ** (-rng.uniform(18, 55) / 20)
        if rng.random() < 0.35:
            x = separated(x, rng)
        x, second = (x / (np.abs(x).max() + 1e-9) * 0.5).astype(np.float32), at / RATE + rng.normal(0, 0.008)
        for j in range(len(on) if together else 1):
            others = sorted(pitches[:j] + pitches[j + 1:])
            picture, envelope, known = clips.clip(x, second, pitches[j])
            if known["share"] >= (0.3 if len(on) == 1 else 0.05):
                out.append({"P": picture, "M": envelope, "O": clips.overlap(pitches[j], others), "near": clips.neighbours(pitches[j], others),
                            "pitch": pitches[j], "string": int(on[j]), "tuning": g["open"], "n": len(on),
                            "kind": drive if g["kind"] == "electric" else 4 + (g["kind"] == "nylon")})
    return out


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("guitars", type=int, help="how many guitars, eight chords each")
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--jobs", type=int, default=8)
    a = ask.parse_args()
    with Pool(a.jobs) as pool:
        rows = [r for got in pool.imap(chords, range(a.seed * 10 ** 6, a.seed * 10 ** 6 + a.guitars), chunksize=8) for r in got]
    songs.save(data.FOLDER / "made.npz", rows)
    print(len(rows), "clips; at once", np.bincount([r["n"] for r in rows]), "strings", np.bincount([r["string"] for r in rows]))


if __name__ == "__main__":
    main()
