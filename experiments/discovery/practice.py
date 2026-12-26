"""Waveform targets with known note events for direct transcription. Training only."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from benchmark import run
from experiments.attribution.audio import roster, paths, read
from experiments.attribution.replay import ROOT
from leadsheet.sound import pitch
from models.common.folds import fold
from models.stringnet import band, made, data

RATE, FPS, SECONDS = 16000, 50, 12
HOP = RATE // FPS
PITCH = 32
KEYS = 56
FOLDER = ROOT / "practice"


def down(x):
    return resample_poly(x, 160, 441, axis=-1).astype("f")


def backing(song, separate):
    _, path, _, _, cents = paths(song)
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    tab, fit, _ = run.lined_up(song.id)
    audio = read(path)
    starts = np.arange(0, audio.shape[1] // 44100 - SECONDS, SECONDS)
    starts = starts[run.taught(tab, fit, starts / speed, SECONDS / speed)]
    if not len(starts):
        raise ValueError("No complete admitted window")
    selected = starts[np.linspace(0, len(starts)-1, min(len(starts), 6)).astype(int)]
    segment = np.concatenate([audio[:, a*44100:(a+SECONDS)*44100] for a in selected], axis=1)
    backing = down(separate(segment, band.BAND)).reshape(2, len(selected), -1).transpose(1, 0, 2)
    np.savez(FOLDER / (song.id + ".npz"), sound=backing, fold=fold(song.artist), start=selected,
             source=hashlib.sha256(path.read_bytes()).hexdigest())


def render(notes, guitar, cache, rng):
    """Render a fresh monophonic signal per string, preserving actual strum timing."""
    sound = np.zeros((6, SECONDS * 44100), np.float32)
    rows = []
    for row in notes:
        start, end, p, s, fret = row
        s, fret = int(s), int(fret)
        if not (0 <= s < 6 and 0 <= fret <= 19 and p == made.STANDARD[s] + fret):
            continue
        a, b = round(start * 44100), min(sound.shape[1], round(end * 44100), round((start + .85) * 44100))
        if a < 0 or b - a < 1323:
            continue
        if (s, fret) not in cache:
            cache[s, fret] = made.note(guitar, s, fret, 38000, 0, rng)[0].astype("f")
        sound[s, a:] = 0
        sound[s, a:b] = cache[s, fret][:b-a] * rng.uniform(.5, 1.3)
        sound[s, b-400:b] *= np.linspace(1., 0., 400)
        rows.append([a / 44100, b / 44100, p, s, fret])
    # Stop the previous label at any interruption on that string.
    last = {}
    for row in rows[::-1]:
        row[1] = min(row[1], last.get(row[3], row[1]))
        last[row[3]] = row[0]
    return sound.sum(0), rows


def performance(job):
    index, folders = job
    rng = np.random.default_rng(128 + index)
    guitar, cache, count = made.guitar(rng, standard=True), {}, 0
    for folder in folders:
        audio, rate = sf.read(folder / "audio.wav", dtype="float32")
        assert rate == 44100 and audio.ndim == 1
        if len(audio) < rate * SECONDS:
            continue
        at = (len(audio) - rate * SECONDS) // 2
        events = json.loads((folder / "truth.json").read_text())["notes"]
        notes = sorted((n["start"] - at/rate, n["end"] - at/rate, n["pitch"], n["string"], n["fret"])
                       for n in events if 0 <= n["start"] - at/rate < SECONDS)
        clean = audio[at:at+rate*SECONDS]
        synthetic, precise = render(notes, guitar, cache, rng)
        for tag, sound, rows in (("mic", clean, notes), ("made", synthetic, precise)):
            if len(rows) < 10:
                continue
            x = down(band.amplified(sound, tag == "mic", rng))
            np.savez(FOLDER / tag / (folder.name + ".npz"), sound=x, rows=np.asarray(rows), instrument=index)
            count += len(rows)
    return count


if __name__ == "__main__":
    start = perf_counter()
    for name in ("made", "mic"):
        (FOLDER / name).mkdir(parents=True)
    folders = sorted((data.FOLDER / "guitarset").iterdir())
    if len(folders) != 360:
        raise ValueError("Expected the checked GuitarSet cache")
    with ProcessPoolExecutor(7) as workers:
        calls = [workers.submit(performance, (i, folders[i::36])) for i in range(36)]
        separate = band.separator(1, True)
        for song in roster():
            backing(song, separate)
        print("backing seconds", perf_counter() - start)
        print("notes", sum(job.result() for job in calls), "total seconds", perf_counter() - start)
