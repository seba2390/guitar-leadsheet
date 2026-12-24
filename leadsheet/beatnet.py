"""Beat This! (Foscarin, Schlueter & Widmer, ISMIR 2024): a transformer that hears
beats and downbeats. Its activations are averaged with madmom's before the bars
are decoded (see `meter`). MIT; the weights are downloaded once."""
import os
from functools import lru_cache

import numpy as np

from . import weights

MODEL = os.environ.get("LEADSHEET_BEATS") or "final0"  # another of its models, for a benchmark
URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"


def weights_path():
    return weights.folder() / f"beat_this-{MODEL}.ckpt"  # its own name for the file


@lru_cache(maxsize=1)
def _model(device):
    from beat_this.inference import Audio2Frames
    fetch()
    return Audio2Frames(str(weights_path()), device)


def fetch():
    """Downloads the weights unless they are there."""
    if MODEL != "final0" and not weights_path().exists():
        raise RuntimeError(f"only final0 is downloaded here, not {MODEL}")
    return weights.fetch(URL, weights_path(), SHA256)


def predict(audio_path, device=None):
    """Activations at 100 fps, columns (beat, downbeat), like madmom's: the first
    is beats that are not downbeats."""
    import soundfile as sf
    import torch

    from .guitarnet import best_device, one_at_a_time
    y, sr = sf.read(str(audio_path), dtype="float32")
    with one_at_a_time, torch.no_grad():
        beat, down = _model(device or best_device())(y, sr)
    beat, down = (torch.sigmoid(v).float().cpu().numpy() for v in (beat, down))
    t = np.arange(2 * len(beat)) / 2  # 50 -> 100 fps
    beat, down = (np.interp(t, np.arange(len(v)), v) for v in (beat, down))
    return np.stack([np.maximum(beat - down, 1e-6), np.maximum(down, 1e-6)], 1).astype(np.float32)
