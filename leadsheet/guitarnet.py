"""The guitar note transcriber: which notes are played, when, and how loud.

A convolutional-recurrent network that regresses the exact onset and offset of
every note (Kong et al., 2021), trained on guitar by Riley et al. ("High
Resolution Guitar Transcription via Domain Adaptation", 2024, and "GAPS",
2024). The weights are theirs (MIT), downloaded once from Hugging Face; the
network is written out here so that nothing but PyTorch is needed to run it.
"""
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import weights

SR = 16000
FPS = 100
HOP = SR // FPS
N_FFT = 2048
N_MELS = 229
MIDI0 = 21                 # 88 notes from A0, like a piano
WINDOW = 10 * SR           # the length it was trained on
MARGIN = SR                # of each window's ends, thrown away
EPS = 0.01                 # its 2-D batch norms were trained with this epsilon
REPO = "https://huggingface.co/xavriley/midi-transcription-models/resolve/main/"
FILE = "guitar-gaps-paper-version-12200_iterations.pth"
SHA256 = "94a7c936ec9fde83686d29007dc256274384e832739cadece39e92cee3b69a7e"


def weights_path():
    """Where the weights are, or go: LEADSHEET_GUITARNET, else torch's own cache."""
    return Path(os.environ.get("LEADSHEET_GUITARNET") or weights.folder() / FILE)


def fetch():
    """Downloads the weights unless they are there."""
    return weights.fetch(REPO + FILE, weights_path(), SHA256)


def _build():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.conv1 = nn.Conv2d(i, o, 3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(o, o, 3, padding=1, bias=False)
            self.bn1, self.bn2 = nn.BatchNorm2d(o, eps=EPS), nn.BatchNorm2d(o, eps=EPS)

        def forward(self, x):
            x = F.relu_(self.bn1(self.conv1(x)))
            return F.avg_pool2d(F.relu_(self.bn2(self.conv2(x))), (1, 2))

    class Head(nn.Module):
        """One view of the notes: sounding, starting, ending, or how loud."""

        def __init__(self):
            super().__init__()
            for k, (i, o) in enumerate(((1, 48), (48, 64), (64, 96), (96, 128)), 1):
                setattr(self, f"conv_block{k}", ConvBlock(i, o))
            self.fc5 = nn.Linear(128 * (N_MELS // 16), 768, bias=False)
            self.bn5 = nn.BatchNorm1d(768)
            self.gru = nn.GRU(768, 256, num_layers=2, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(512, 88)

        def seen(self, x):
            for k in range(1, 5):
                x = getattr(self, f"conv_block{k}")(x)
            x = self.fc5(x.transpose(1, 2).flatten(2))
            return F.relu(self.bn5(x.transpose(1, 2)).transpose(1, 2))

        def forward(self, x):
            # the recurrent layers go frame by frame, which takes about as long for many windows as for one, so they
            # get all of them together; the layers before them need the memory, and get a few at a time
            return torch.sigmoid(self.fc(self.gru(torch.cat([self.seen(some) for some in x.split(4)]))[0]))

    class GuitarNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
            self.register_buffer("mel", torch.zeros(N_FFT // 2 + 1, N_MELS))
            self.bn0 = nn.BatchNorm2d(N_MELS, eps=EPS)
            self.frame_model, self.reg_onset_model = Head(), Head()
            self.reg_offset_model, self.velocity_model = Head(), Head()
            self.reg_onset_gru = nn.GRU(88 * 2, 256, batch_first=True, bidirectional=True)
            self.reg_onset_fc = nn.Linear(512, 88)
            self.frame_gru = nn.GRU(88 * 3, 256, batch_first=True, bidirectional=True)
            self.frame_fc = nn.Linear(512, 88)

        def spectrogram(self, y):
            """Log-mel spectrogram, batch x 1 x frames x mels."""
            s = torch.stft(y, N_FFT, HOP, window=self.window, center=True, pad_mode="reflect",
                           return_complex=True)
            power = (s.real ** 2 + s.imag ** 2).transpose(1, 2)
            return (10 * torch.log10(torch.clamp(power @ self.mel, min=1e-10))).unsqueeze(1)

        def forward(self, y):
            x = self.bn0(self.spectrogram(y).transpose(1, 3)).transpose(1, 3)
            frame, onset = self.frame_model(x), self.reg_onset_model(x)
            offset, velocity = self.reg_offset_model(x), self.velocity_model(x)
            h, _ = self.reg_onset_gru(torch.cat((onset, onset ** 0.5 * velocity), 2))
            onset = torch.sigmoid(self.reg_onset_fc(h))
            h, _ = self.frame_gru(torch.cat((frame, onset, offset), 2))
            return onset, offset, torch.sigmoid(self.frame_fc(h)), velocity

    return GuitarNet()


@lru_cache(maxsize=1)
def _model(device):
    import torch

    # the checkpoint also holds numpy scalars from its training log
    ma = np.core.multiarray
    safe = [ma._reconstruct, ma.scalar, np.ndarray, np.dtype,
            *(type(np.dtype(t)) for t in ("float64", "float32", "int64", "uint32"))]
    with torch.serialization.safe_globals(safe):
        state = torch.load(fetch(), map_location="cpu", weights_only=True)
    state = state.get("model", state)
    state = {**{k: v for k, v in state.items() if "_extractor." not in k},
             "mel": state["logmel_extractor.melW"]}
    net = _build()
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).eval()


one_at_a_time = threading.RLock()  # networks take turns on the graphics card, while others get their sound ready


def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def anywhere(work, device=None):
    """work(device) on the graphics card (CUDA or Metal), or on the processor where there is none or it refuses."""
    device = device or best_device()
    with one_at_a_time:
        try:
            return work(device)
        except (RuntimeError, NotImplementedError):
            if device == "cpu":
                raise
            return work("cpu")


def predict(audio_path, device=None, batch=32):
    """The network's view of a recording, frames (100 a second) x 88 notes each:
    {"onset", "offset", "frame", "velocity"}. Windows overlap, and the edges of
    each are thrown away, so every frame is heard with a second of context."""
    import librosa
    import torch

    y, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    device = device or best_device()
    hop = WINDOW - 2 * MARGIN
    n = max(1, int(np.ceil(max(len(y) - WINDOW, 0) / hop)) + 1)
    y2 = np.pad(y, (0, max(WINDOW + hop * (n - 1) - len(y), 0)))
    x = np.stack([y2[i * hop: i * hop + WINDOW] for i in range(n)])
    names = ("onset", "offset", "frame", "velocity")
    total = hop // HOP * (n - 1) + WINDOW // HOP + 1
    out = {k: np.zeros((total, 88), np.float32) for k in names}
    step, margin = hop // HOP, MARGIN // HOP
    with one_at_a_time, torch.no_grad():
        net = _model(device)
        for b in range(0, n, batch):
            res = net(torch.from_numpy(x[b: b + batch]).to(device))
            for k, v in zip(names, res):
                v = v.float().cpu().numpy()
                for j, w in enumerate(v):
                    i = b + j
                    lo = 0 if i == 0 else margin
                    hi = len(w) if i == n - 1 else step + margin
                    out[k][i * step + lo: i * step + hi] = w[lo:hi]
    frames = int(len(y) / HOP) + 1
    return {k: v[:frames] for k, v in out.items()}


def _peaks(x, threshold, neighbour):
    """Local maxima along time that fall off monotonically for `neighbour` frames
    each side, and where between the frames the peak really is (-0.5 .. 0.5)."""
    n = len(x)
    ok = x > threshold
    ok[:neighbour] = False
    ok[max(n - neighbour, 0):] = False
    for i in range(neighbour):
        a = np.zeros_like(ok)
        a[i + 1:] = x[1: n - i] >= x[: n - i - 1]     # x[t-i] >= x[t-i-1]
        ok &= a
        a = np.zeros_like(ok)
        a[: n - i - 1] = x[i: n - 1] >= x[i + 1:]     # x[t+i] >= x[t+i+1]
        ok &= a
    shift = np.zeros_like(x)
    t, k = np.nonzero(ok)
    prev, here, nxt = x[t - 1, k], x[t, k], x[t + 1, k]
    shift[t, k] = (nxt - prev) / np.maximum(here - np.minimum(prev, nxt), 1e-6) / 2
    return ok, np.clip(shift, -0.5, 0.5)


def notes(out, onset_threshold=0.4, offset_threshold=0.3, frame_threshold=0.1, max_s=6.0):
    """Notes from the network's output: [{"start", "end", "pitch", "amp"}], amp 0-1."""
    on, on_shift = _peaks(out["onset"], onset_threshold, 2)
    off, off_shift = _peaks(out["offset"], offset_threshold, 4)
    frame, n = out["frame"], len(out["frame"])
    res = []
    for k in np.nonzero(on.any(0))[0]:
        starts = np.nonzero(on[:, k])[0]
        ends = np.nonzero(off[:, k])[0]
        silent = np.nonzero(frame[:, k] <= frame_threshold)[0]
        for a, limit in zip(starts, np.append(starts[1:], n)):
            limit = min(limit - 1, a + int(max_s * FPS))
            j = np.searchsorted(silent, a + 1)
            stop = int(silent[j]) if j < len(silent) else limit
            fin, shift = min(stop, limit), 0.0
            j = np.searchsorted(ends, a + 1)
            if j < len(ends) and ends[j] <= fin and (stop > limit or ends[j] - a > stop - ends[j]):
                # the offset it heard, unless the note went silent long after
                fin = int(ends[j])
                shift = float(off_shift[fin, k])
            start = (a + float(on_shift[a, k])) / FPS
            res.append({"start": max(start, 0.0), "end": max((fin + shift) / FPS, start + 0.02),
                        "pitch": int(k) + MIDI0, "amp": float(out["velocity"][a, k]),
                        "conf": float(out["onset"][a, k])})
    res.sort(key=lambda x: (x["start"], x["pitch"]))
    return res
