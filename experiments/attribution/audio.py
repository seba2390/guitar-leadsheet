"""Fixed front end only. No fitted chooser, estimated tuning or reader in training features."""
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from benchmark import catalog, recordings, run, score, tabs
from benchmark.admission.isolated import who
from experiments.attacks.replay import others, panel
from experiments.attacks.stems import clock
from leadsheet.notes import notechooser as chooser, guitarnet, dettato
from leadsheet.sound import features, pitch
from models.common.folds import fold
from .replay import ROOT

RATE = 44100
MOMENTS = (-.06, .005, .045, .105, .20, .34)


def roster():
    songs = catalog.lessons()
    if len(songs) != 143 or len({who(s.artist) for s in songs}) != len({(who(s.artist), fold(s.artist)) for s in songs}):
        raise ValueError("Check roster and artist exclusions")
    return catalog.train_songs()


def key(song, files):
    h = hashlib.sha256()
    for path in files:
        h.update(Path(path).read_bytes())
    h.update(str((song.id, fold(song.artist), guitarnet.SHA256, dettato.SHA256)).encode())
    return h.hexdigest()


def read(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE or x.shape[1] != 2:
        raise ValueError("Expected stereo 44.1 kHz")
    return x.T


def spectrum(sound, times, midi, device="cuda"):
    """Batched attack patches. Relative partial levels, stereo balance and local contrast."""
    x = torch.as_tensor(sound, device=device)
    window = torch.hann_window(4096, device=device)
    bins = torch.arange(1, 13, device=device)
    offsets = torch.tensor(MOMENTS, device=device) * RATE
    frames = offsets.round().long()[:, None] + torch.arange(-2048, 2048, device=device)
    patches = []
    for i in range(0, len(times), 512):
        at = torch.as_tensor(times[i:i + 512], device=device)
        p = torch.as_tensor(midi[i:i + 512], device=device)
        idx = (at * RATE).round().long()[:, None, None] + frames
        block = x[:, idx.clamp(0, x.shape[-1] - 1)] * window
        fft = torch.fft.rfft(block, n=8192).abs().permute(1, 2, 0, 3)
        f = 440 * 2 ** ((p - 69) / 12) * 8192 / RATE
        line = (f[:, None] * bins).round().long()
        def level(index):
            return fft.gather(-1, index[:, None, None].expand(-1, len(MOMENTS), 2, -1).clamp(0, 4096))
        peak = torch.maximum(level(line), torch.maximum(level(line - 2), level(line + 2)))
        energy = peak.mean(2)
        side = (level(line - 6) + level(line + 6)).mean(2) / 2
        floor = energy.amax((1, 2), keepdim=True) * .003 + 1e-6
        log = (energy + floor).log()
        pan = (peak[:, :, 0] - peak[:, :, 1]) / (2 * energy + 10 * floor)
        patches.append(torch.stack([log - log.amax((1, 2), keepdim=True),
                                    log - (side + floor).log(), pan], 1).cpu().numpy())
    return np.concatenate(patches)


def maps(notes, views):
    t = np.array([n["start"] for n in notes])
    p = np.array([n["pitch"] for n in notes])
    rows = [(p - 55) / 20, np.array([n["amp"] for n in notes]),
            np.array([min(1., n["end"] - n["start"]) for n in notes])]
    for v, fps in zip(views, (100, 50, 100, 50)):
        onset = chooser._Map(np.maximum(v["onset"], v.get("onset2", 0)), fps)
        frame = chooser._Map(v["frame"], fps)
        rows.extend([onset.most(t, p, fps // 25), frame.most(t + .12, p, fps // 25)])
        rows.extend(onset.most(t, p + j, fps // 25) for j in (-19, -12, -7, 7, 12, 19))
        rows.extend(frame.most(t + dt, p, fps // 25) for dt in (-.12, .02, .25, .48))
    return np.stack(rows, 1).astype("f")


def labels(tab, fit, notes, speed):
    """Match once on the recording clock. Unmatched is a weak outcome, never verified noise."""
    est = [dict(n, start=n["start"] / speed, i=i) for i, n in enumerate(notes)]
    inside = run.taught(tab, fit, [e["start"] for e in est])
    valid = [e for ok, e in zip(inside, est) if ok]
    y = np.full((len(notes), 4), -1, np.int64)
    y[inside, 0] = 0
    for _, e in score.match(fit, others(tab), valid):
        y[e["i"], 0] = 1
    for n, e in score.match(fit, tabs.main_guitar(tab).notes, valid):
        y[e["i"]] = 2, n.string, min(19, n.fret), int(fit(n.end) - fit(n.start) >= .3)
    return y


def extract(sub, mix, alone, wide, cents):
    net = features.guitar_notes(wide, sub)["all"]
    band = features.whole_band(wide, sub)
    isolated = features.by_itself(alone, sub)
    notes, _ = chooser.heard_by_all(net, band, None)
    t, p = (np.array([n[k] for n in notes]) for k in ("start", "pitch"))
    offset = cents / 100 if abs(cents) < pitch.MIN_CENTS else 0
    audio = np.stack([spectrum(read(path), t, p + offset) for path in (mix, alone)], 1)
    return notes, dict(t=t, p=p, x=maps(notes, (net, band, *isolated)), audio=audio.astype("e"))


def paths(song):
    if song.split != "train" or not recordings.audio_of(song.id):
        raise ValueError("Expected admitted train recording")
    folder = run.folder(song.id)
    cents = int((folder / "cents.txt").read_text())
    sub = clock(folder, cents)
    stems = sub if sub != folder else folder / "stems/htdemucs/mix"
    wide = stems / ("guitar.wav" if sub != folder else "no_vocals.wav")
    return sub, sub / "mix.wav", stems / "alone.wav", wide, cents


def prepare(song):
    sub, mix, alone, wide, cents = paths(song)
    tab, fit, tight = run.lined_up(song.id)
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    sources = [__file__, chooser.__file__, features.__file__, pitch.__file__, score.__file__,
               catalog.tab_of(song.id), recordings.audio_of(song.id), run.folder(song.id) / "timing.npz",
               run.folder(song.id) / "cents.txt", mix, alone, wide,
               *(sub / ("feat_" + name + ".npz") for name in ("guitarnet", "dettato_maps", "alone_guitarnet", "alone_dettato"))]
    token = key(song, sources)
    notes, data = extract(sub, mix, alone, wide, cents)
    y = labels(tab, fit, notes, speed) if tight >= score.TIGHT else np.full((len(notes), 4), -1)
    with (ROOT / "real" / (song.id + ".npz")).open("xb") as file:
        np.savez(file, **data, y=y, token=token, fold=fold(song.artist))
    return len(notes)


if __name__ == "__main__":
    (ROOT / "real").mkdir(parents=True)
    start = perf_counter()
    first = panel()
    for group in (first[:1], first[1:], [s for s in roster() if s not in first]):
        print(len(group), sum(map(prepare, group)), perf_counter() - start, torch.cuda.max_memory_allocated() / 2**20)
