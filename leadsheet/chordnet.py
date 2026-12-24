"""lv-chordia: a chord network with a large vocabulary (Jiang et al., "Large-Vocabulary
Chord Transcription via Chord Structure Decomposition", ISMIR 2019). It hears the
triad and the seventh separately, which madmom's major/minor network can't. MIT;
its weights come with the package."""
import hashlib
import io
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np

SR, HOP = 22050, 512
FPS = SR / HOP


# lv-chordia 1.1.0's five weight files. They are old-style pickles, which can run
# code when opened, so each is opened only if it is exactly the file expected.
SHA256 = (
    "921b42d5d1cf9ce1c0c0e45a74d409b8066e0acec46058ef74e24ee0fb540761",
    "bcb75859e0efa256696cf5da396b320093317b9b1d9560c304f46c25fe1f8b17",
    "acddf85c3fff29954c4877021177d72e2cba9f729ce80c1010f054c477bf3f61",
    "65d81a3ab73435aaaade586981b4cabdf57b8953d76052703e6968c32ef8421c",
    "5ff6b0ec85640e17a09a9b3de68c93fdd45adc24488e8fa9be5715c28d561122",
)


@lru_cache(maxsize=1)
def _models():
    import torch
    from lv_chordia.chordnet_ismir_naive import ChordNet
    from lv_chordia.mir.common import CACHE_DATA_PATH

    nets = []
    for i, digest in enumerate(SHA256):
        # its own loader fails from PyTorch 2.16 on, which refuses such files
        f = Path(CACHE_DATA_PATH) / f"joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s{i}.best.sdict"
        data = f.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{f} is not the file lv-chordia 1.1.0 comes with")
        net = ChordNet(None)
        net.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)["net"])
        net.init_settings(False)
        nets.append(net)
    return nets


def predict(audio_path):
    """Frame probabilities (43 a second), the mean of its five networks: the triad
    (none, then 12 roots each of maj, min, sus4, sus2, dim, aug) and the seventh
    (none, 7, b7, bb7)."""
    import librosa
    import torch

    from .guitarnet import one_at_a_time
    y, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    c = librosa.hybrid_cqt(y, sr=SR, hop_length=HOP, bins_per_octave=36, n_bins=288,
                           fmin=librosa.note_to_hz("F#0"), tuning=None)
    c = np.abs(c).T.astype(np.float32)
    outs, nets = [], _models()
    # its networks know CUDA only: on a Mac they stay on the processor, beside those on the graphics card
    with one_at_a_time if nets[0].use_gpu else nullcontext(), torch.no_grad():
        for net in nets:
            x = torch.from_numpy(c)
            outs.append(net.inference(x.cuda() if net.use_gpu else x))
    return {"triad": np.mean([o[0] for o in outs], 0), "seventh": np.mean([o[2] for o in outs], 0)}
