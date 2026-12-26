"""Cache a single official DeFormer-S pass; only the isolated guitar changes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np
import soundfile as sf
from scipy.signal import correlate

from benchmark import recordings, run
from leadsheet.notes import dettato, guitarnet
from leadsheet.sound import features, pitch
from .replay import panel, ROOT

CHECKSUM = "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718"
SLOTS = "drums bass vocals piano ac_guitar e_guitar wind pitched_perc keys sitar sfx strings".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def location(song):
    root = run.folder(song.id)
    if song.split != "train" or not recordings.audio_of(song.id):
        raise ValueError("Expected an admitted train recording")
    key = [CHECKSUM, digest(Path(__file__)), digest(root / "mix.wav"), digest(root / "timing.npz"),
           *(digest(Path(m.__file__)) for m in (pitch, features, guitarnet, dettato)),
           digest(root / "cents.txt"), digest(root / "stems/htdemucs/mix/alone.wav"),
           guitarnet.SHA256, dettato.SHA256, run.fold(song.artist)]
    return ROOT / song.id / CHECKSUM / key[2] / hashlib.sha256(json.dumps(key).encode()).hexdigest()


def inputs(song, kind):
    out = location(song) / kind
    if not (out / "alone.wav").is_file():
        raise FileNotFoundError(out)
    return out, out / "no_vocals.wav"


def clock(folder, cents):
    return folder / f"retuned{cents:+d}" if abs(cents) >= pitch.MIN_CENTS else folder


def maps(song, kind):
    out, _ = inputs(song, kind)
    cents = int((run.folder(song.id) / "cents.txt").read_text())
    sub = clock(out, cents)
    return features.by_itself(sub / "alone.wav", sub)


def separate(song, separator, out):
    import torch
    source = run.folder(song.id) / "mix.wav"
    mix, rate = sf.read(source, dtype="float32", always_2d=True)
    if rate != 44100 or mix.shape[1] != 2 or not np.isfinite(mix).all() or not mix.any():
        raise ValueError("Not a finite non-silent stereo 44.1 kHz mix")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.inference_mode():
        signals = separator.separate(torch.from_numpy(mix.T.copy()), rate)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if set(signals) != set(SLOTS):
        raise ValueError("Incomplete separation")
    total = np.zeros_like(mix)
    levels = {}
    for name, signal in signals.items():
        x = signal.cpu().numpy().T
        if x.shape != mix.shape or not np.isfinite(x).all():
            raise ValueError(name)
        levels[name] = float(np.sqrt(np.mean(x * x)))
        total += x
        sf.write(out / f"{name}.wav", x, rate, subtype="FLOAT")
    # The family stems need not resemble the mix. Check the summed waveform for a common delay.
    i = len(mix) // 2
    part = slice(i - rate, i + rate)
    lag = int(correlate(total[part, 0], mix[part, 0], mode="full").argmax() - len(mix[part]) + 1)
    if abs(lag) > rate // 1000:
        raise ValueError(f"Unexpected delay: {lag} samples")
    stats = dict(seconds=elapsed, audio=len(mix) / rate, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                 lag=lag, rms=levels, silent=[k for k, v in levels.items() if v < 1e-7],
                 bytes=sum(p.stat().st_size for p in out.glob("*.wav")))
    (out / "stats.json").write_text(json.dumps(stats))
    print(stats, flush=True)


def prepare(song, kind, folder):
    root = run.folder(song.id)
    old = root / "stems/htdemucs/mix"
    cents = int((root / "cents.txt").read_text())
    read = lambda p: sf.read(p, dtype="float32", always_2d=True)[0]
    slots = {"sum": ("ac_guitar", "e_guitar"), "blend": ("ac_guitar", "e_guitar"),
             "competitors": ("piano", "bass", "keys", "vocals")}
    signal = sum(read(folder.parent / "pass" / f"{name}.wav") for name in slots.get(kind, (kind,)))
    demucs = read(old / "alone.wav")
    if demucs.shape != signal.shape or not np.isfinite(signal).all():
        raise ValueError("Incompatible audio")
    if kind == "blend":
        signal = .5 * (signal + demucs)
    level = np.sqrt(np.mean(signal ** 2))
    if level < 1e-7 and kind in ("sum", "blend"):
        raise ValueError("Silent guitar")
    print(kind, "rms relative to Demucs", round(float(level / np.sqrt(np.mean(demucs ** 2))), 3),
          "peak", round(float(np.abs(signal).max()), 3), flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp)
        sf.write(out / "alone.wav", signal, 44100, subtype="FLOAT")
        sub = clock(out, cents)
        if sub != out:
            pitch.retune(out / "alone.wav", sub / "alone.wav", cents)
        if kind in ("sum", "blend"):
            shutil.copyfile(old / "no_vocals.wav", out / "no_vocals.wav")
            for p in clock(root, cents).glob("feat_*.npz"):
                if not p.name.startswith("feat_alone_"):
                    shutil.copyfile(p, sub / p.name)
            if sub != out:
                for name in ("mix.wav", "guitar.wav"):
                    shutil.copyfile(clock(root, cents) / name, sub / name)
        features.by_itself(sub / "alone.wav", sub)
        out.rename(folder / kind)


if __name__ == "__main__":
    import torch
    from deformer import Separator, load_model
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    for path, expected in ((args.checkpoint, CHECKSUM), (guitarnet.weights_path(), guitarnet.SHA256),
                           (dettato.weights_path(), dettato.SHA256)):
        if digest(path) != expected:
            raise ValueError(f"Wrong checkpoint: {path}")
    separator = None
    for song in panel()[:1 if args.profile else None]:
        start = perf_counter()
        folder = location(song)
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder.parent / "pass").exists():
            if separator is None:
                separator = Separator(load_model(args.checkpoint, device="cuda"))
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                separate(song, separator, Path(tmp))
                Path(tmp).rename(folder.parent / "pass")
        for kind in (["sum"] if args.profile else ["sum", "blend", "ac_guitar", "e_guitar", "competitors"]):
            if not (folder / kind).exists():
                prepare(song, kind, folder)
        print("preparation", perf_counter() - start, "peak MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)
