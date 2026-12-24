"""FretNet: hears which fret sounds on each string, frame by frame.

A small network trained on GuitarSet: a constant-Q
spectrogram goes through a few convolutions and a bidirectional GRU, and for
each of the six strings it gives the probability of every fret (or silence) in
each frame, plus the probability that a note starts there. Notes come out with
their string and fret, so the tab and the chord shapes no longer have to be
guessed from pitches alone.
"""
from functools import lru_cache
import functools
import os
from pathlib import Path

import numpy as np

from .tuning import STANDARD

SR = 22050
HOP = 256
FPS = SR / HOP
BINS_PER_OCT = 24
FMIN_MIDI = 36            # C2: a little below the low E, for its harmonics' sake
N_BINS = 7 * BINS_PER_OCT  # up to C9
N_FRETS = 20               # frets 0-19 (class 0 = silent, k = fret k-1)
N_CLASSES = N_FRETS + 1
# LEADSHEET_FRETNET points at other weights, for trying a new model
WEIGHTS = Path(os.environ.get("LEADSHEET_FRETNET") or Path(__file__).with_name("data") / "fretnet.pt")


def cqt(audio_path):
    """Log-magnitude CQT, frames x bins, float32."""
    import librosa

    y, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    c = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(FMIN_MIDI),
                           n_bins=N_BINS, bins_per_octave=BINS_PER_OCT))
    return np.log1p(10.0 * c).T.astype(np.float32)


def labels(notes, n_frames, shift=0):
    """Per-frame string classes (frames x 6, int) and onsets (frames x 6, float)
    from notes with "string" and "fret"; `shift` semitones moves every fret
    (pitch-shift augmentation). None if a shifted fret falls off the neck."""
    cls = np.zeros((n_frames, 6), np.int64)
    ons = np.zeros((n_frames, 6), np.float32)
    for n in notes:
        s, f = int(n["string"]), int(n["fret"]) + shift
        if not 0 <= f < N_FRETS:
            return None
        a = int(round(n["start"] * FPS))
        b = max(int(round(n["end"] * FPS)), a + 1)
        if a >= n_frames:
            continue
        cls[a:min(b, n_frames), s] = f + 1
        ons[a, s] = 1.0
    return cls, ons


def build(hidden=192, ch=48):
    import torch
    from torch import nn

    class FretNet(nn.Module):
        def __init__(self):
            super().__init__()

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

            self.conv = nn.Sequential(
                block(1, ch), block(ch, ch), nn.MaxPool2d((1, 2)),
                block(ch, 2 * ch), block(2 * ch, 2 * ch), nn.MaxPool2d((1, 2)),
                block(2 * ch, 2 * ch), nn.Dropout(0.2))
            feat = 2 * ch * (N_BINS // 4)
            self.proj = nn.Sequential(nn.Linear(feat, 512), nn.ReLU(), nn.Dropout(0.3))
            self.rnn = nn.GRU(512, hidden, num_layers=2, batch_first=True, bidirectional=True,
                              dropout=0.2)
            self.frets = nn.Linear(2 * hidden, 6 * N_CLASSES)
            self.onsets = nn.Linear(2 * hidden, 6)

        def forward(self, x):  # x: batch x frames x bins
            b, t, f = x.shape
            h = self.conv(x.unsqueeze(1))              # b x c x t x f'
            h = h.permute(0, 2, 1, 3).reshape(b, t, -1)
            h, _ = self.rnn(self.proj(h))
            return self.frets(h).view(b, t, 6, N_CLASSES), self.onsets(h)

    return FretNet()


def load(path, device="cpu"):
    """A FretNet from saved weights, built at the size they were trained at."""
    import torch

    state = torch.load(path, map_location="cpu")
    net = build(hidden=state["rnn.weight_hh_l0"].shape[1], ch=state["conv.0.0.weight"].shape[0])
    net.load_state_dict(state)
    return net.to(device).eval()


@lru_cache(maxsize=1)
def _model(device):
    return load(WEIGHTS, device)


@functools.lru_cache(maxsize=None)
def weights_id():
    """A short fingerprint of the weights file, for naming cached output."""
    import hashlib
    return hashlib.sha1(WEIGHTS.read_bytes()).hexdigest()[:10]


def available():
    return WEIGHTS.exists()


def predict(audio_path, device=None, chunk=2000):
    """Per-frame fret probabilities (frames x 6 x classes) and onset
    probabilities (frames x 6), and the frame times."""
    import torch

    from .guitarnet import one_at_a_time
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    x = cqt(audio_path)
    outs_f, outs_o = [], []
    with one_at_a_time, torch.no_grad():
        net = _model(device)
        for a in range(0, len(x), chunk):
            xb = torch.from_numpy(x[a:a + chunk]).unsqueeze(0).to(device)
            f, o = net(xb)
            outs_f.append(torch.softmax(f, -1)[0].cpu().numpy())
            outs_o.append(torch.sigmoid(o)[0].cpu().numpy())
    frets = np.concatenate(outs_f) if outs_f else np.zeros((0, 6, N_CLASSES), np.float32)
    onsets = np.concatenate(outs_o) if outs_o else np.zeros((0, 6), np.float32)
    return frets, onsets, np.arange(len(frets)) / FPS


def notes(frets, onsets, min_frames=3, onset_threshold=0.5, min_prob=0.4):
    """Notes from the frame predictions: on each string, a run of the same fret,
    split where a new onset is heard."""
    out = []
    best = frets.argmax(-1)                     # frames x 6
    conf = frets.max(-1)
    for s in range(6):
        k, n = 0, len(best)
        while k < n:
            c = best[k, s]
            if c == 0 or conf[k, s] < min_prob:
                k += 1
                continue
            j = k + 1
            while j < n and best[j, s] == c and onsets[j, s] < onset_threshold:
                j += 1
            if j - k >= min_frames:
                amp = float(conf[k:j, s].mean())
                out.append({"start": k / FPS, "end": j / FPS, "pitch": STANDARD[s] + int(c) - 1,
                            "string": s, "fret": int(c) - 1, "amp": amp})
            k = j
    out.sort(key=lambda n: (n["start"], n["string"]))
    return out


def shape_probs(frets, t0, t1):
    """For a chord held from t0 to t1: per string, the mean probability of each
    fret (and of silence), 6 x classes."""
    a, b = int(t0 * FPS), max(int(t1 * FPS), int(t0 * FPS) + 1)
    seg = frets[a:b]
    if not len(seg):
        return None
    return seg.mean(0)


def shape_from_notes(tab_notes, t0, t1):
    """The same table as shape_probs(), from notes already on strings: per string,
    the share of the time each fret sounds (and is silent)."""
    p = np.zeros((6, N_CLASSES), np.float32)
    for n in tab_notes:
        ov = min(n["end"], t1) - max(n["start"], t0)
        if ov > 0.03 and 0 <= n["fret"] < N_FRETS:
            p[n["string"], n["fret"] + 1] += ov / max(t1 - t0, 0.05)
    p /= np.maximum(p.sum(1, keepdims=True), 1.0)
    p[:, 0] = 1.0 - p.sum(1)
    return p


def shape_from_probs(p, played=0.25):
    """A chord shape from shape_probs(): a string is played when that much of its
    probability is on some fret; then the fret heard most."""
    out = []
    for s in range(6):
        sound = 1.0 - float(p[s, 0])
        out.append(int(p[s, 1:].argmax()) if sound >= played else None)
    return out


def string_costs(note, frets, strings=STANDARD, look=8):
    """What each string costs for a note, by ear: minus the log-probability of its
    fret there over the note's first `look` frames."""
    a = int(note["start"] * FPS)
    seg = frets[a: max(a + 1, min(int(note["end"] * FPS), a + look))]
    out = np.full(6, 12.0)
    for s in range(6):
        f = note["pitch"] - strings[s]
        if 0 <= f < N_FRETS:
            out[s] = -np.log(float(seg[:, s, f + 1].mean()) + 1e-4) if len(seg) else 0.0
    return out


def assign_strings(notes, frets):
    """Each note on the string where FretNet hears it most, one by one. Notes no
    string can play are dropped."""
    out = []
    for n in notes:
        if STANDARD[0] <= n["pitch"] < STANDARD[-1] + N_FRETS:
            s = int(np.argmin(string_costs(n, frets)))
            out.append({**n, "string": s, "fret": n["pitch"] - STANDARD[s]})
    return out


def shape_runs(frets, t0, t1, min_frames=6):
    """The chord shape held from t0 to t1, the way a player's hand reads it: a
    string counts when FretNet hears it sounding for at least `min_frames`
    frames (70 ms), and its fret is the one heard longest."""
    a = int(t0 * FPS)
    b = max(int(t1 * FPS), a + 1)
    am = frets[a:b].argmax(-1)
    out = []
    for s in range(6):
        c = am[:, s]
        c = c[c > 0]
        out.append(int(np.bincount(c).argmax()) - 1 if len(c) >= min_frames else None)
    return out
