"""madmom's networks, run much faster with the same weights and the same answers.

madmom goes through the spectrogram and its recurrent networks a frame at a time in Python, and convolves one pair
of channels at a time. Here frames are transformed many at once, the recurrent layers are compiled (numba), the
networks of an ensemble run side by side, and the convolutional ones go through PyTorch, on the graphics card (CUDA or
Metal) when there is one. What comes out differs from
madmom's by rounding only (test_madnet.py).
"""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from numba import njit

from .guitarnet import anywhere


f32, i32 = np.float32, np.int32
# Each array is read from 0 up, by itself: only such loops become vector instructions (numba checks other places
# for being below zero), and those are what makes this fast, on Apple's chips as elsewhere.
fast = njit(nogil=True, cache=True, error_model="numpy", fastmath={"contract", "reassoc", "nsz"})


@fast
def _exp(x, y, whole, power):
    """y = e^x to float32's precision; numba's own takes one number at a time on ARM. whole, power: room for as
    many int32, and the same memory read as float32."""
    for k in range(x.size):
        v = x[k]
        v = f32(-87) if v < f32(-87) else v
        v = f32(87) if v > f32(87) else v
        n = np.floor(v * f32(1.44269504) + f32(0.5))
        r = (v - n * f32(0.693359375)) + n * f32(2.12194440e-4)
        p = f32(1.9875691500e-4)
        p = p * r + f32(1.3981999507e-3)
        p = p * r + f32(8.3334519073e-3)
        p = p * r + f32(4.1665795894e-2)
        p = p * r + f32(1.6666665459e-1)
        p = p * r + f32(5.0000001201e-1)
        y[k] = p * r * r + r + f32(1)
        whole[k] = i32((i32(n) + i32(127)) * i32(1 << 23))
    for k in range(x.size):
        y[k] *= power[k]


@fast
def _steps(given, back, peep, out):
    """An LSTM layer with peepholes. given: frames x (4 x units), what the input adds to the input gate, forget gate,
    cell and output gate, biases included; back: units x (4 x units), the same of the last output; peep: 3 x units."""
    n = out.shape[1]
    one, two = f32(1), f32(2)
    x, a, e, whole = np.empty(4 * n, f32), np.empty(3 * n, f32), np.empty(3 * n, f32), np.empty(3 * n, i32)
    power = whole.view(f32)
    x_in, x_keep, x_cell, x_out = x[:n], x[n:2 * n], x[2 * n:3 * n], x[3 * n:]
    a0, a1, a2, e0, e1, e2 = a[:n], a[n:2 * n], a[2 * n:], e[:n], e[n:2 * n], e[2 * n:]
    a01, e01, whole01, power01 = a[:2 * n], e[:2 * n], whole[:2 * n], power[:2 * n]
    p_in, p_keep, p_out = peep[0], peep[1], peep[2]
    state, last = np.zeros(n, f32), np.zeros(n, f32)
    for t in range(out.shape[0]):
        now, heard = given[t], out[t]
        for k in range(x.size):
            x[k] = now[k]
        for j in range(n):
            by, row = last[j], back[j]
            for k in range(x.size):
                x[k] += by * row[k]
        for k in range(n):  # sigmoid(v) = 1 / (1 + e^-v), tanh(v) = 2 / (1 + e^-2v) - 1
            a0[k] = -(x_in[k] + state[k] * p_in[k])
            a1[k] = -(x_keep[k] + state[k] * p_keep[k])
            a2[k] = -two * x_cell[k]
        _exp(a, e, whole, power)
        for k in range(n):
            state[k] = (two / (one + e2[k]) - one) / (one + e0[k]) + state[k] / (one + e1[k])
        for k in range(n):
            a0[k] = -(x_out[k] + state[k] * p_out[k])
            a1[k] = -two * state[k]
        _exp(a01, e01, whole01, power01)
        for k in range(n):
            last[k] = (two / (one + e1[k]) - one) / (one + e0[k])
            heard[k] = last[k]


@lru_cache(maxsize=None)
def _lstm_weights(layer):
    gates = (layer.input_gate, layer.forget_gate, layer.cell, layer.output_gate)
    side = lambda name: np.ascontiguousarray(np.hstack([np.asarray(getattr(g, name), np.float32) for g in gates]))
    peep = np.stack([np.asarray(g.peephole_weights, np.float32) for g in (gates[0], gates[1], gates[3])])
    return side("weights"), side("bias"), side("recurrent_weights"), peep


def _lstm(layer, data):
    into, bias, back, peep = _lstm_weights(layer)
    out = np.empty((len(data), peep.shape[1]), np.float32)
    # an array read backwards would be multiplied the slow way
    _steps(np.ascontiguousarray(data) @ into + bias, back, peep, out)
    return out


def _recurrent(net, data):
    """A network of bidirectional LSTM layers with others on top."""
    from madmom.ml.nn import layers as kinds
    data = np.asarray(data, np.float32)
    for layer in net.layers:
        if isinstance(layer, kinds.BidirectionalLayer):
            data = np.hstack((_lstm(layer.fwd_layer, data), _lstm(layer.bwd_layer, data[::-1])[::-1]))
        else:
            data = layer(data)
    return data


def _threads():
    return int(os.environ.get("OMP_NUM_THREADS") or min(8, os.cpu_count() or 1))


RATE = 44100


def _signal(wav):
    """The recording in one channel, as madmom reads it."""
    from madmom.audio.signal import SignalProcessor
    return SignalProcessor(num_channels=1, sample_rate=RATE)(str(wav))


@lru_cache(maxsize=None)
def _bands(size, num_bands, fmin, fmax, unique):
    from madmom.audio.filters import LogarithmicFilterbank
    from madmom.audio.stft import fft_frequencies
    return np.asarray(LogarithmicFilterbank(fft_frequencies(size // 2, RATE), num_bands=num_bands, fmin=fmin, fmax=fmax,
                                            norm_filters=True, unique_filters=unique), np.float32)


def _spectrogram(y, size, fps, num_bands, fmin, fmax, unique=True, together=512):
    """madmom's LogarithmicFilteredSpectrogram: frames around every 1/fps second x bands."""
    from scipy.fft import rfft
    hop, frames = RATE / fps, int(np.ceil(len(y) / (RATE / fps)))
    top = np.iinfo(y.dtype).max if np.issubdtype(y.dtype, np.integer) else 1
    window = (np.hanning(size) / top).astype(np.float32)
    y = np.pad(np.asarray(y), (size // 2, size))
    all_frames = np.lib.stride_tricks.sliding_window_view(y, size)
    at = (np.arange(frames) * hop).astype(int)
    bands = _bands(size, num_bands, fmin, fmax, unique)
    out = np.empty((frames, bands.shape[1]), np.float32)
    for a in range(0, frames, together):
        out[a:a + together] = np.abs(rfft(all_frames[at[a:a + together]] * window)[:, :-1]) @ bands
    return np.log10(out + np.float32(1))


def _with_rises(y, size, num_bands):
    """The spectrogram for the beats, and how much each band has risen since half a window before."""
    from madmom.audio.spectrogram import _diff_frames
    x = _spectrogram(y, size, 100, num_bands, 30, 17000)
    back = _diff_frames(0.5, RATE / 100, size)
    rise = np.zeros_like(x)
    rise[back:] = np.maximum(x[back:] - x[:-back], 0)
    return np.hstack((x, rise))


@lru_cache(maxsize=1)
def _beat_nets():
    from madmom.ml.nn import NeuralNetwork
    from madmom.models import DOWNBEATS_BLSTM
    return [NeuralNetwork.load(f) for f in DOWNBEATS_BLSTM]


def downbeats(wav):
    """RNNDownBeatProcessor()(wav): frames (100 a second) x (beat, downbeat)."""
    y = _signal(wav)
    with ThreadPoolExecutor(_threads()) as pool:
        x = np.hstack(list(pool.map(lambda how: _with_rises(y, *how), ((1024, 3), (2048, 6), (4096, 12)))))
        heard = list(pool.map(lambda net: _recurrent(net, x), _beat_nets()))
    return (sum(heard) / len(heard))[:, 1:]


def _torch(net, device):
    """The layers of a convolutional network as functions of a tensor: 1 x channels x frames x bins."""
    import torch
    import torch.nn.functional as F
    from madmom.ml.nn import activations, layers as kinds
    bends = {activations.linear: lambda x: x, activations.relu: torch.relu, activations.elu: F.elu, None: lambda x: x}
    put = lambda a: torch.tensor(np.array(a, np.float32), device=device)
    steps = []
    for layer in net.layers:
        if isinstance(layer, kinds.ConvolutionalLayer):
            assert layer.pad == "valid" and layer.stride in (None, 1, (1, 1))
            w = put(np.transpose(layer.weights, (1, 0, 2, 3))[:, :, ::-1, ::-1])  # madmom convolves, PyTorch correlates
            b = put(np.broadcast_to(np.ravel(layer.bias), w.shape[:1]))
            steps.append(lambda x, w=w, b=b, bend=bends[layer.activation_fn]: bend(F.conv2d(x, w, b)))
        elif isinstance(layer, kinds.BatchNormLayer):
            of = lambda a: put(np.ravel(a))[:, None, None]
            mean, by, beta = of(layer.mean), of(np.asarray(layer.gamma) * layer.inv_std), of(layer.beta)
            steps.append(lambda x, m=mean, g=by, b=beta, bend=bends[layer.activation_fn]: bend((x - m) * g + b))
        elif isinstance(layer, kinds.MaxPoolLayer):
            assert layer.axis is None
            steps.append(lambda x, size=tuple(layer.size), by=tuple(layer.stride): F.max_pool2d(x, size, by))
        elif isinstance(layer, kinds.PadLayer):
            assert tuple(layer.axes) == (0, 1)
            steps.append(lambda x, n=layer.width, v=float(layer.value): F.pad(x, (n, n, n, n), value=v))
        elif isinstance(layer, kinds.AverageLayer):
            assert tuple(layer.axis) == (0, 1)
            steps.append(lambda x: x.mean((2, 3)))
        else:
            raise TypeError(f"{type(layer).__name__} isn't known here")
    return steps


def _convolved(steps, data, device):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(data, np.float32)).to(device)[None, None]
    with torch.inference_mode():
        for step in steps:
            x = step(x)
    return x


@lru_cache(maxsize=2)
def _chords(device):
    from madmom.ml.nn import NeuralNetwork
    from madmom.models import CHORDS_CNN_FEAT
    return _torch(NeuralNetwork.load(CHORDS_CNN_FEAT[0]), device)


def chord_features(wav, device=None):
    """CNNChordFeatureProcessor()(wav): frames (10 a second) x 128."""
    x = np.pad(_spectrogram(_signal(wav), 8192, 10, 24, 60, 2600), ((11, 11), (0, 0)))

    def work(device):
        heard = _convolved(_chords(device), x, device)[0].mean(2)  # over the bins, then over three frames
        return ((heard[:, :-2] + heard[:, 1:-1] + heard[:, 2:]) / 3).T.cpu().numpy()
    return anywhere(work, device)


@lru_cache(maxsize=2)
def _keys(device):
    from madmom.ml.nn import NeuralNetwork
    from madmom.models import KEY_CNN
    return [_torch(NeuralNetwork.load(f), device) for f in KEY_CNN]


def key_probabilities(wav, device=None):
    """CNNKeyRecognitionProcessor()(wav), as 24 numbers."""
    import torch
    x = _spectrogram(_signal(wav), 8192, 5, 24, 65, 2100)

    def work(device):
        heard = torch.stack([_convolved(steps, x, device)[0] for steps in _keys(device)]).mean(0)
        return torch.softmax(heard, 0).cpu().numpy()
    return anywhere(work, device)


@lru_cache(maxsize=1)
def _chroma_nets():
    from madmom.ml.nn import NeuralNetwork
    from madmom.models import CHROMA_DNN
    return [NeuralNetwork.load(f) for f in CHROMA_DNN]


def deep_chroma(wav):
    """DeepChromaProcessor()(wav): frames (10 a second) x 12, from A up."""
    x = np.pad(_spectrogram(_signal(wav), 8192, 10, 24, 65, 2100), ((7, 7), (0, 0)))
    x = np.lib.stride_tricks.sliding_window_view(x, 15, 0).transpose(0, 2, 1)  # each with seven on either side
    x = np.ascontiguousarray(x).reshape(len(x), -1)
    return sum(net(x) for net in _chroma_nets()) / len(_chroma_nets())
