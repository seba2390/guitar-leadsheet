"""Line a tab up with its recording: which second of the audio each second of the tab is."""
from dataclasses import dataclass

import numpy as np

SR, HOP = 22050, 2205  # ten frames a second
SURE = 0.5


@dataclass
class Fit:
    tab: np.ndarray    # seconds in the tab, rising
    audio: np.ndarray  # the same moments in the recording
    pace: float        # recording seconds per tab second, over the whole song
    match: float       # how alike the pitches are along the way, 0 to about 1.5
    lead: float        # how much better the tab's own key fits than any other, at a constant pace
    wobble: float      # seconds the path strays from its own ten-second average

    @property
    def score(self):
        """Above SURE: the right recording. A wrong song fits no key best and its path wanders.
        Fitted on 39 songs with expert chord timings, each against its own recording and three
        others: leaving each song out in turn, 33 of 39 right ones and 0 of 117 wrong ones pass."""
        return 50.9 * self.lead - 14.9 * self.wobble + 1.45

    @property
    def sure(self):
        return self.score > SURE

    def __call__(self, t):
        return np.interp(t, self.tab, self.audio)


def _unit(c):
    return c / np.maximum(np.linalg.norm(c, axis=0, keepdims=True), 1e-6)


def tab_features(tab):
    """Pitch classes sounding (12) and starting (12), ten times a second."""
    n = int(np.ceil(tab.duration * SR / HOP)) + 1
    on, off, fps = np.zeros((12, n)), np.zeros((12, n)), SR / HOP
    for track in tab.tracks:
        if not any(track.tuning):  # drums
            continue
        for note in track.notes:
            a, z = note.start * fps, max(note.end, note.start + 0.1) * fps
            i, j = min(int(np.ceil(a)), n - 1), min(int(np.ceil(z)), n)
            on[note.midi % 12, i:j] += np.exp(-np.arange(j - i) / (1.5 * fps))
            off[note.midi % 12, min(int(round(a)), n - 1)] += 1
    return _smooth(on, off)


def audio_features(path):
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    q = np.abs(librosa.cqt(y, sr=SR, hop_length=512, fmin=librosa.note_to_hz("C2"), n_bins=72,
                           tuning=librosa.estimate_tuning(y=y, sr=SR)))
    q = np.log1p(20 * q / (np.percentile(q, 99) + 1e-9))
    rise = np.maximum(np.diff(q, axis=1, prepend=q[:, :1]), 0)
    t, grid = np.arange(q.shape[1]) * 512 / SR, np.arange(0, len(y) / SR, HOP / SR)
    on, off = (np.stack([np.interp(grid, t, row) for row in x.reshape(6, 12, -1).sum(axis=0)]) for x in (q, rise))
    return _smooth(on, off)


def _smooth(on, off):
    k = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
    off = np.stack([np.convolve(r, k, "same") for r in off])
    on = np.sqrt(on)
    return np.vstack([_unit(on - on.min(axis=0)), 0.7 * _unit(off) * (off.sum(axis=0) > 1e-3)])


def _up(t, k):
    """The features of the tab k semitones higher."""
    return np.vstack([np.roll(t[:12], k, axis=0), np.roll(t[12:], k, axis=0)])


def _straight(t, a):
    """For each of the twelve keys, the best fit at one constant pace: (likeness, pace, start frame)."""
    n, m = t.shape[1], a.shape[1]
    best = [(-1.0, 1.0, 0)] * 12
    size = 1 << int(np.ceil(np.log2(m + 1.2 * n + 1)))
    fa = np.fft.rfft(a, size)
    for pace in np.arange(0.85, 1.1501, 0.0025):
        k = int(n * pace)
        ft = np.conj(np.fft.rfft(np.stack([np.interp(np.arange(k) / pace, np.arange(n), row) for row in t]), size))
        lags = np.arange(-k // 3, m - k // 2)
        for up in range(12):
            r = np.fft.irfft((fa * _up(ft, up)).sum(axis=0), size)[lags % size] / k
            j = int(np.argmax(r))
            best[up] = max(best[up], (float(r[j]), float(pace), int(lags[j])))
    return best


def _follow(t, a, pace, start, room):
    """The best path near a constant pace: (likeness, audio frame of each tab frame)."""
    n, m, w = t.shape[1], a.shape[1], int(room * SR / HOP)
    base, d = np.round(start + pace * np.arange(n)).astype(int), np.arange(-w, w + 1)
    at = base[:, None] + d
    like = np.where((at >= 0) & (at < m), np.einsum("fi,fid->id", t, a[:, np.clip(at, 0, m - 1)]), 0.0)
    # moving a frame off the pace costs a little, so that the path does so only where the music does
    step, total, back = 0.25, like[0].copy(), np.zeros((n, len(d)), dtype=np.int8)
    for i in range(1, n):
        ways = np.stack([np.r_[-np.inf, total[:-1]] - step, total, np.r_[total[1:], -np.inf] - step])
        k = np.argmax(ways, axis=0)
        back[i], total = k - 1, like[i] + ways[k, np.arange(len(d))]
    j, y, match = int(np.argmax(total)), np.empty(n), 0.0
    for i in range(n - 1, -1, -1):
        y[i] = start + pace * i + d[j]
        match += like[i, j] / n
        j += back[i, j]
    return float(match), y


def align(tab, audio, room=10.0, heard=None):
    """The Fit of a tab to a recording, which may start earlier and end later than the tab. The tab's
    tempo may be off by 15%, and the player may drift `room` seconds from a constant pace. `heard`: the recording's
    audio_features, when they are known already."""
    a = audio_features(audio) if heard is None else heard
    t = tab_features(tab)
    keys = _straight(t, a)
    _, pace, start = keys[0]
    match, y = _follow(t, a, pace, start, room)
    lead = keys[0][0] - max(k[0] for k in keys[1:])
    x, y = np.arange(len(y)) * HOP / SR, y * HOP / SR
    kernel = np.hanning(43)[1:-1]  # tempo wanders slowly: smooth over about two seconds
    drift = np.convolve(np.pad(y - pace * x, 20, "edge"), kernel / kernel.sum(), "valid")
    own = y - pace * x
    wobble = float(np.sqrt(np.mean((own - np.convolve(np.pad(own, 50, "edge"), np.ones(101) / 101, "valid")) ** 2)))
    return Fit(x, np.maximum.accumulate(pace * x + drift), pace, match, lead, wobble)


FINE = 256  # samples per frame when looking closely


def _attacks(path):
    """How strongly each pitch class starts (12) and anything at all starts (1), 86 times a second."""
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    q = np.log1p(20 * np.abs(librosa.cqt(y, sr=SR, hop_length=FINE, fmin=librosa.note_to_hz("C2"), n_bins=72,
                                         tuning=librosa.estimate_tuning(y=y, sr=SR))))
    rise = np.maximum(q[:, 2:] - q[:, :-2], 0)
    pitched = np.pad(rise, ((0, 0), (1, 1))).reshape(6, 12, -1).sum(axis=0)
    overall = librosa.onset.onset_strength(y=y, sr=SR, hop_length=FINE)[:pitched.shape[1]]
    unit = lambda x: (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-9)
    return unit(pitched), unit(np.pad(overall, (0, pitched.shape[1] - len(overall))))


def _starts(tab):
    """(when, pitch class) of every note of a pitched track, once each."""
    found = {(round(n.start, 3), n.midi % 12) for t in tab.tracks if any(t.tuning) for n in t.notes}
    return np.array(sorted(found)).reshape(-1, 2)


def refine(tab, audio, fit, reach=0.2):
    """(the Fit moved so that notes start where they are heard to, its tightness).

    Every second of the tab, the eight seconds around it are tried up to `reach` seconds early and
    late; the path through those tries that is best while changing slowly is the new one."""
    pitched, overall = _attacks(audio)
    fps, starts = SR / FINE, _starts(tab)
    at, pc = np.round(fit(starts[:, 0]) * fps).astype(int), starts[:, 1].astype(int)
    w = int(reach * fps)
    lags, m = np.arange(-w, w + 1), pitched.shape[1]

    def heard(rows, frames):
        k = frames[:, None] + lags
        return np.where((k >= 0) & (k < m), rows[..., np.clip(k, 0, m - 1)] if rows.ndim == 1
                        else rows[pc[:, None], np.clip(k, 0, m - 1)], 0.0)

    def around(x, centers, half):
        total = np.vstack([np.zeros(len(lags)), np.cumsum(x, axis=0)])
        a, b = np.searchsorted(starts[:, 0], centers - half), np.searchsorted(starts[:, 0], centers + half)
        return (total[b] - total[a]) / np.maximum(b - a, 4)[:, None]

    centers = np.arange(0.0, tab.duration + 1, 1.0)
    score = around(heard(pitched, at), centers, 4.0) - 0.15 * (lags / fps / 0.1) ** 2  # the first fit is about right
    # a change of one frame (12 ms) between one second and the next is cheap, a jump isn't
    n, cost = len(lags), 0.02 * np.abs(lags[:, None] - lags[None]) ** 1.5
    total, back = score[0].copy(), np.zeros((len(centers), n), int)
    for i in range(1, len(centers)):
        ways = total[None] - cost
        back[i] = np.argmax(ways, axis=1)
        total = score[i] + ways[np.arange(n), back[i]]
    path = np.empty(len(centers), int)
    path[-1] = int(np.argmax(total))
    for i in range(len(centers) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    move = np.interp(fit.tab, centers, np.convolve(np.pad(lags[path] / fps, 1, "edge"), np.ones(3) / 3, "valid"))
    new = Fit(fit.tab, np.maximum.accumulate(fit.audio + move), fit.pace, fit.match, fit.lead, fit.wobble)

    return new, tightness(tab, overall, new)


def tightness(tab, overall, fit):
    """How much louder attacks are where the tab's notes start than a fifth of a second around them,
    in standard deviations. Loudness isn't what the fit was made with, so this checks it."""
    fps = SR / FINE
    lags = np.arange(-20, 21)
    when = np.round(fit(np.unique(np.round(_starts(tab)[:, 0], 2))) * fps).astype(int)
    k = when[(when >= 20) & (when < len(overall) - 28)][:, None] + 4 + lags  # the loudness curve is 4 frames late
    if not len(k):
        return 0.0
    mean = overall[k].mean(axis=0)
    return float(mean[np.abs(lags) <= 3].max() - mean.mean())
