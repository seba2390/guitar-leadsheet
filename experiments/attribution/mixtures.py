"""Inject computed distractors into admitted train excerpts before both separations."""
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import lfilter
import soundfile as sf

from benchmark import run, score, tabs
from leadsheet.sound import separate, pitch
from models.common.folds import fold
from models.stringnet import made
from .audio import ROOT, RATE, roster, paths, read, extract, labels, key


def distractor(rng, guitar, kind, midi, cents):
    t = np.arange(int(.48 * RATE)) / RATE
    if kind == 0:
        choices = np.flatnonzero((guitar["open"] <= midi) & (guitar["open"] >= midi - 19))
        string = int(rng.choice(choices))
        fret = int(midi - guitar["open"][string])
        x, _ = made.note(guitar, string, fret, len(t), 0, rng)
    else:
        string = fret = -1
        hz = 440 * 2 ** ((midi + cents / 100 - 69) / 12)
        phase = 2 * np.pi * hz * t
        if kind == 1:  # bass
            x = np.sin(phase) + .36 * np.sin(phase * 2)
        elif kind == 2:  # stretched piano partials
            x = sum(np.cos(phase * k * (1 + .00008 * k*k)) / k for k in range(1, 10))
        elif kind == 3:  # voiced vowel with vibrato
            x = sum(np.sin(k * (phase + .6 * np.sin(32*t))) *
                    (.1 + np.exp(-((k * hz - 750) / 200)**2)) / k for k in range(1, 12))
            x *= np.minimum(t * 20, 1)
        elif kind == 4:
            x = rng.normal(size=len(t)) * np.exp(-40*t) + np.sin(450*t) * np.exp(-22*t)
        else:
            x = np.sin(phase) + .25 * np.sin(phase * 3)
    x = lfilter([1, rng.uniform(-.7, .7)], [1], x)
    x = np.tanh(x * rng.uniform(.25, 2)) * np.exp(-t * rng.uniform(3, 10))
    delay = rng.integers(600, 3000)
    x[delay:] += .25 * x[:-delay]
    return x / (x.std() + 1e-6), string, fret


def mix(song, seed):
    sub, path, _, _, cents = paths(song)
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    offset = cents if speed == 1 else 0
    rng = np.random.default_rng(seed)
    length = 40
    ref = tabs.main_guitar(tab).notes
    at = fit(np.array([n.start for n in ref])) * speed
    audio = read(path)
    starts = np.arange(0, audio.shape[1] // RATE - length)
    starts = starts[run.taught(tab, fit, starts / speed, length / speed)]
    start = int(max(starts, key=lambda a: ((at > a + 1) & (at < a + length - 1)).sum()))
    clip = audio[:, start * RATE:(start + length) * RATE].copy()
    guitar = made.guitar(rng, standard=True)
    guitar["off"] = offset
    strokes = np.unique(at[(at > start + 1) & (at < start + length - 1)])
    events = []
    for j, t in enumerate(rng.choice(strokes, min(100, len(strokes)), replace=False)):
        kind = j % 6
        pitch0 = ref[np.argmin(abs(at - t))].midi
        midi = int(np.clip(pitch0 if j % 5 == 0 else
                           pitch0 + (12 if kind == 5 else rng.choice([-7, -5, 3, 5, 7])), 40, 81))
        if kind == 1:
            midi = int(np.clip(midi - 12, 30, 48))
        x, string, fret = distractor(rng, guitar, kind, midi, offset)
        pan = rng.uniform(-.8, .8)
        gain = clip.std() * 10 ** (rng.uniform(-16, -3) / 20)
        for dt in ([0, .165] if j % 4 == 0 else [0]):
            i = round((t - start + dt) * RATE)
            clip[:, i:i+len(x)] += gain * np.array([[1-pan], [1+pan]]) * x
            events.append((i / RATE, midi, kind, string, fret))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wav = folder / "mix.wav"
        sf.write(wav, clip.T / max(1., abs(clip).max()), RATE, subtype="FLOAT")
        wide = separate.separate(wav, folder / "stems", device="cuda")["guitar"]
        notes, data = extract(folder, wav, separate.alone(wide), wide, offset)
    timed = [dict(n, start=n["start"] + start) for n in notes]
    y = labels(tab, fit, timed, speed)
    # Only existing main matches and identifiable injections. Mask collisions on either side.
    y[y[:, 0] != 2] = -1
    count = 0
    for t, midi, kind, _, _ in events:
        if kind == 4:
            continue
        near = (data["p"] == midi) & (abs(data["t"] - t) <= .1)
        if any(abs(a - start - t) <= .2 and n.midi == midi for a, n in zip(at, ref)):
            y[near] = -1
            count += 1
        elif near.sum() == 1:
            y[near, 0] = 1
    with np.load(ROOT / "real" / (song.id + ".npz")) as z:
        parent = z["token"]
    with (ROOT / "mix" / (song.id + ".npz")).open("xb") as file:
        np.savez(file, **data, y=y, events=events, seed=seed, start=start, parent=parent,
                 token=key(song, [__file__, made.__file__, separate.__file__]), fold=fold(song.artist))
    return np.array([len(events), count, sum(y[:, 0] == 1), sum(y[:, 0] == 2)])


if __name__ == "__main__":
    (ROOT / "mix").mkdir(parents=True)
    start = perf_counter()
    total = np.zeros(4, int)
    for i, song in enumerate(roster()):
        counts = mix(song, 450 + i)
        if counts is not None:
            total += counts
            print(i, total, round(perf_counter() - start, 2))
