"""Chord training data from real strings: notes cut from GuitarSet's
hexaphonic (one channel per string) recordings, put together as the chord
shapes guitarists play, strummed.

    python -m bench.chord_synth index --players 00,01,02    # note snippets per string and fret
    python -m bench.chord_synth make --n 6000 --out pool_a  # clips: CQT + labels

GuitarSet (Xi et al., 2018, CC BY 4.0), from the Hugging Face mirror
jhartquist/guitarset, which also fixes two takes' note timings. Only the
players given (the training players) are cut; test players are never used.
Each clip is 2 to 5 chords, each strummed 1 to 4 times, every string of a
strum a real recording of that string at that fret, onsets staggered like a
strum, with the pickup's sound moved towards the microphone's by an EQ learned
from the same takes. Labels are exact: per frame and string, the fret sounding.
"""
import argparse
import io
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from leadsheet import fretnet as fn

ROOT = Path(__file__).resolve().parent
HEX = ROOT / "data" / "gs_hex"
OUT = ROOT / "data" / "chord_synth"
IDX = OUT  # where the snippet index lives (set by --index)


def _read_track(job):
    """Hex channels (6 x samples, fn.SR, float16), notes, and the mic/pickup EQ."""
    path, g, players = job
    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf

    t = pq.ParquetFile(path).read_row_group(g, columns=["track_id", "notes", "audio_hex_debleeded",
                                                         "audio_mono_mic", "audio_mono_pickup_mix"])
    out = []
    for r in t.to_pylist():
        if r["track_id"].split("_")[0] not in players:
            continue
        hexa, sr = sf.read(io.BytesIO(r["audio_hex_debleeded"]["bytes"]), always_2d=True)
        hexa = librosa.resample(hexa.T.astype(np.float32), orig_sr=sr, target_sr=fn.SR)
        mic, sr2 = sf.read(io.BytesIO(r["audio_mono_mic"]["bytes"]))
        pick, sr3 = sf.read(io.BytesIO(r["audio_mono_pickup_mix"]["bytes"]))
        n = min(len(mic), len(pick))
        # how the microphone hears the guitar compared with the pickup: a smooth
        # gain per frequency, from the two recordings of the same take
        M = np.abs(librosa.stft(mic[:n].astype(np.float32), n_fft=2048)).mean(1)
        P = np.abs(librosa.stft(pick[:n].astype(np.float32), n_fft=2048)).mean(1)
        eq = np.convolve(M / (P + 1e-6), np.ones(9) / 9, mode="same").astype(np.float32)
        notes = [{"start": x["onset_s"], "end": x["offset_s"], "pitch": int(round(x["midi"])),
                  "string": int(x["string"])} for x in r["notes"]]
        out.append((r["track_id"], hexa.astype(np.float16), notes, eq))
    return out


def index(players):
    import glob

    IDX.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(HEX / "data" / "train" / "*.parquet")))
    import pyarrow.parquet as pq

    jobs = [(f, g, set(players)) for f in files for g in range(pq.ParquetFile(f).metadata.num_row_groups)]
    snippets = {}  # (string, fret) -> list of (track, start sample, end sample)
    audio, eqs = {}, []
    with Pool(12) as pool:
        for rows in pool.imap_unordered(_read_track, jobs):
            for tid, hexa, notes, eq in rows:
                audio[tid] = hexa
                eqs.append(eq)
                for n in notes:
                    f = n["pitch"] - fn.TUNING[n["string"]]
                    if not 0 <= f < fn.N_FRETS or n["end"] - n["start"] < 0.15:
                        continue
                    a = int(n["start"] * fn.SR)
                    b = min(int(n["end"] * fn.SR), a + int(3.0 * fn.SR), hexa.shape[1])
                    snippets.setdefault((n["string"], f), []).append((tid, a, b))
    np.savez(IDX / "audio.npz", **audio)
    np.save(IDX / "eqs.npy", np.stack(eqs))
    (IDX / "snippets.json").write_text(json.dumps({f"{s},{f}": v for (s, f), v in snippets.items()}))
    have = sorted(snippets)
    print(len(audio), "takes,", sum(len(v) for v in snippets.values()), "snippets,",
          len(have), "string/fret pairs")


_STATE = {}


def _init():
    from leadsheet import shapes

    _STATE["audio"] = dict(np.load(IDX / "audio.npz"))
    _STATE["eqs"] = np.load(IDX / "eqs.npy")
    sn = json.loads((IDX / "snippets.json").read_text())
    _STATE["snip"] = {tuple(map(int, k.split(","))): v for k, v in sn.items()}
    # shapes to draw from: library shapes that spell a chord, weighted by how
    # idiomatic and comfortable they are
    f, _ = shapes.library()
    _, _, quality, prior = shapes.shape_tables()
    chordy = (quality >= 0).any(0)
    have = np.array([all(x < 0 or (st, int(x)) in _STATE["snip"] for st, x in enumerate(row)) for row in f])
    ok = chordy & have
    _STATE["lib"] = f[ok]
    pr = prior[ok].astype(np.float64)
    w = np.exp(pr - pr.max())
    _STATE["w"] = w / w.sum()


def _snippet(s, fret, rng):
    tid, a, b = random.choice(_STATE["snip"][(s, fret)])
    x = _STATE["audio"][tid][s, a:b].astype(np.float32)
    return x / (np.abs(x).max() + 1e-6)


def _clip(seed):
    import librosa
    from scipy import signal

    rng = np.random.default_rng(seed)
    random.seed(seed)
    dur = rng.uniform(3.0, 6.0)
    n = int(dur * fn.SR)
    y = np.zeros(n, np.float32)
    notes = []
    t = rng.uniform(0, 0.3)
    while t < dur - 0.3:
        # an idiomatic shape most of the time, any library shape sometimes
        lib = _STATE["lib"]
        k = rng.choice(len(lib), p=_STATE["w"]) if rng.random() < 0.8 else rng.integers(len(lib))
        shape = lib[k]
        chord_len = rng.uniform(0.6, 2.5)
        strums = int(rng.integers(1, 5))
        for j in range(strums):
            st = t + j * chord_len / strums
            if st >= dur - 0.1:
                break
            down = rng.random() < 0.6
            order = range(6) if down else range(5, -1, -1)
            # a strum, or now and then the shape picked string by string
            gap = rng.uniform(0.005, 0.035) if rng.random() < 0.75 else rng.uniform(0.08, 0.3)
            # sometimes only part of the shape is struck (bass note, top strings)
            strings = [s for s in order if shape[s] >= 0]
            if rng.random() < 0.25 and len(strings) > 3:
                strings = strings[:rng.integers(2, len(strings))] if down else strings[-rng.integers(2, len(strings)):]
            end = min(t + chord_len, dur) if j == strums - 1 else t + (j + 1) * chord_len / strums
            for i, s in enumerate(strings):
                on = st + i * gap
                x = _snippet(s, int(shape[s]), rng)
                a = int(on * fn.SR)
                b = min(n, a + len(x), int(end * fn.SR) + int(0.05 * fn.SR))
                if b <= a:
                    continue
                fade = np.ones(b - a, np.float32)
                fade[-min(256, b - a):] = np.linspace(1, 0, min(256, b - a))
                y[a:b] += x[:b - a] * fade * rng.uniform(0.5, 1.0)
                notes.append({"start": on, "end": b / fn.SR, "string": s, "fret": int(shape[s]),
                              "pitch": fn.TUNING[s] + int(shape[s])})
        t += chord_len
    # the pickup made to sound like the microphone, then the usual tone changes
    eq = _STATE["eqs"][rng.integers(len(_STATE["eqs"]))]
    Y = librosa.stft(y, n_fft=2048)
    y = librosa.istft(Y * eq[:, None], length=n)
    if rng.random() < 0.4:
        from bench.train_fretnet import TONES, tone
        y = tone(y, TONES[rng.integers(len(TONES))], rng)
    if rng.random() < 0.5:
        b, a = signal.butter(2, rng.uniform(60, 120), "high", fs=fn.SR)
        y = signal.lfilter(b, a, y)
    y = (y / (np.abs(y).max() + 1e-6) * rng.uniform(0.3, 0.9)).astype(np.float32)
    y += rng.normal(0, rng.uniform(0, 0.003), n).astype(np.float32)
    c = np.abs(librosa.cqt(y, sr=fn.SR, hop_length=fn.HOP, fmin=librosa.midi_to_hz(fn.FMIN_MIDI),
                           n_bins=fn.N_BINS, bins_per_octave=fn.BINS_PER_OCT))
    x = np.log1p(10.0 * c).T.astype(np.float16)
    return x, notes


def _init_at(idx):
    global IDX
    IDX = Path(idx)
    _init()


def make(n, out, seed0=0, jobs=16):
    d = OUT / out
    d.mkdir(parents=True, exist_ok=True)
    with Pool(jobs, initializer=_init_at, initargs=(str(IDX),)) as pool:
        for i, (x, notes) in enumerate(pool.imap_unordered(_clip, range(seed0, seed0 + n), chunksize=8)):
            np.save(d / f"{i:06d}.npy", x)
            (d / f"{i:06d}.json").write_text(json.dumps(notes))
            if i % 500 == 0:
                print(i, flush=True)
    print("made", n, "clips in", d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "make"])
    ap.add_argument("--players", default="00,01,02")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="pool_a")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index", default="", help="snippet index folder name (default: the main one)")
    a = ap.parse_args()
    if a.index:
        IDX = OUT / a.index
    if a.cmd == "index":
        index(a.players.split(","))
    else:
        make(a.n, a.out, a.seed)
