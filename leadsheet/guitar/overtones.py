"""One note of a recording as the network sees it.

A thick string stretches its overtones more than a thin one, and where a note is played changes how loud each of them is
and how fast it fades. So a note becomes a picture of its overtones: how loud it is at and just beside where each should
be, in the moments around the attack."""
import numpy as np

RATE = 44100
OVERTONES = 24
CENTS = np.arange(-40, 81, 6.0)                       # beside where an overtone should be
MOMENTS = (-0.07, 0.035, 0.07, 0.11, 0.16, 0.22, 0.30)  # seconds from the attack; an eighth picture is a longer look
SHORT, LONG, PADDED = 4096, 8192, 16384               # samples looked at, and what they are padded to
BANDS = np.geomspace(70, 12000, 49)                   # of the envelope, in Hz
PITCHES = np.arange(36, 89)                           # that a guitar can play
FLOOR = 80                                            # dB below the loudest that count as silence


def hertz(midi):
    return 440 * 2 ** ((np.asarray(midi, float) - 69) / 12)


def _side_by_side(work, pieces):
    """The work on each piece, on as many cores as this process may use (OMP_NUM_THREADS)."""
    from concurrent.futures import ThreadPoolExecutor
    import torch
    with ThreadPoolExecutor(torch.get_num_threads()) as pool:
        return list(pool.map(work, pieces))


def frames(sound, seconds, size):
    """The `size` samples around each of these moments, silence beyond the ends."""
    first = np.round(np.asarray(seconds, float) * RATE).astype(int) - size // 2
    inside, out = (first >= 0) & (first + size <= len(sound)), np.zeros((*first.shape, size))
    if inside.any():
        out[inside] = np.lib.stride_tricks.sliding_window_view(sound, size)[first[inside]]
    for at in zip(*np.nonzero(~inside)):
        lo, hi = max(first[at], 0), min(first[at] + size, len(sound))
        if hi > lo:
            out[at][lo - first[at]:hi - first[at]] = sound[lo:hi]
    return out


def spectra(sound, seconds, size):
    """How loud each frequency is around each of these moments: moments x lines."""
    from scipy.fft import rfft
    window = np.hanning(size)
    x = rfft(frames(sound, seconds, size) * window, PADDED, axis=-1)
    return np.sqrt(x.real ** 2 + x.imag ** 2) / window.sum() * 2


def _lines(freq):
    """(the line below each frequency, how far it is to the next, whether there is one)"""
    line, last = np.asarray(freq) * PADDED / RATE, PADDED // 2
    i = np.minimum(line.astype(int), last - 1)
    return i, line - i, line < last


def level(spec, freq):
    """The spectrum at any frequencies, between its lines too. Spectra come first: `spec` is a x lines, `freq` a x anything."""
    i, part, there = _lines(freq)
    at = (np.arange(len(spec)) * spec.shape[-1]).reshape(-1, *[1] * (i.ndim - 1)) + i
    flat = spec.reshape(-1)
    return np.where(there, flat[at] * (1 - part) + flat[at + 1] * part, 0.0)


def salience(spec, midi, overtones=8):
    """How strongly each pitch sounds: the sum of its overtones, the higher ones counting less. a x lines, a x pitches."""
    k = np.arange(1, overtones + 1)
    freq = hertz(midi)[..., None] * k
    best = np.max([level(spec, freq * 2 ** (c / 1200)) for c in (-20, 0, 20)], 0)
    return (best ** 0.5 * 0.84 ** (k - 1)).sum(-1)


def attacks(sound, seconds, midi, reach=0.09, size=2048):
    """For each note (when its own overtones rise most near this moment, how many dB they rise there). Only the few lines around
    its overtones are worked out, not whole spectra: that is many times faster."""
    seconds, midi = np.asarray(seconds, float), np.asarray(midi)
    steps, window = np.arange(-reach, reach + 0.001, 0.012), np.hanning(size)
    when, rises = np.empty(len(midi)), np.empty(len(midi))
    around = np.r_[steps - 0.045, steps + 0.045]
    bend = np.array([-25, 0, 25])

    def of_pitch(p):
        i, part, there = _lines((hertz(p) * np.arange(1, 7))[:, None] * 2 ** (bend / 1200))
        lines, where = np.unique(np.r_[i.ravel(), i.ravel() + 1], return_inverse=True)
        low, high = where.reshape(2, *i.shape)
        turn = 2 * np.pi / PADDED * np.arange(size)[:, None] * lines
        waves = np.hstack((np.cos(turn), np.sin(turn))) * window[:, None] / window.sum() * 2
        for some in np.array_split(np.flatnonzero(midi == p), np.ceil((midi == p).sum() / 64)):
            x = frames(sound, seconds[some, None] + around, size).reshape(-1, size) @ waves
            loud = np.hypot(x[:, :len(lines)], x[:, len(lines):])
            loud = np.where(there, loud[:, low] * (1 - part) + loud[:, high] * part, 0.0).max(2)
            loud = (np.log10(loud ** 2 + 1e-9).mean(1) * 10).reshape(len(some), 2, -1)
            rise = loud[:, 1] - loud[:, 0] - 3 * np.abs(steps) / reach
            best = rise.argmax(1)
            when[some], rises[some] = seconds[some] + steps[best], rise[np.arange(len(some)), best]

    _side_by_side(of_pitch, np.unique(midi))
    return when, rises


def attack(sound, second, midi, reach=0.09):
    """The same of one note."""
    when, rise = attacks(sound, [second], [midi], reach)
    return float(when[0]), float(rise[0])


def _decibels(x):
    """0 (silence) to 1 (the loudest of this note)"""
    top = x.reshape(len(x), -1).max(1).reshape(-1, *[1] * (x.ndim - 1))
    return np.clip(20 * np.log10(x / (top + 1e-9) + 1e-9), -FLOOR, 0) / FLOOR + 1


_TRIES, _EDGES = np.arange(-60, 61, 4.0), (BANDS * PADDED / RATE).astype(int)


def _some(sound, seconds, midi):
    n, k = len(midi), np.arange(1, 7)
    long = spectra(sound, seconds + 0.12, LONG)
    short = spectra(sound, seconds[:, None] + np.r_[MOMENTS, 0.05], SHORT)
    freq = hertz(midi)
    tried = level(long, freq[:, None, None] * k * 2 ** (_TRIES[:, None] / 1200))
    off = _TRIES[(tried ** 0.5 * 0.8 ** k).sum(2).argmax(1)]
    freq = freq * 2 ** (off / 1200)
    where = freq[:, None, None] * np.arange(1, OVERTONES + 1)[:, None] * 2 ** (CENTS / 1200)
    each = np.broadcast_to(where[:, None], (n, len(MOMENTS), *where.shape[1:])).reshape(-1, *where.shape[1:])
    seen = level(short[:, :len(MOMENTS)].reshape(len(each), -1), each).reshape(n, len(MOMENTS), *where.shape[1:])
    picture = _decibels(np.concatenate([seen, level(long, where)[:, None]], 1))
    three = np.stack([short[:, 0], short[:, -1], long], 1)[..., :_EDGES[-1]]
    envelope = _decibels(np.maximum.reduceat(three, _EDGES[:-1], 2))
    # the lines near an overtone of its own, from each one's first to its last
    lo, hi = int(60 * PADDED / RATE), int(6000 * PADDED / RATE)
    m = np.arange(1, 41)
    middle, wide = freq[:, None] * m * (1 + 0.00005 * m * m), np.maximum(16, 0.012 * freq[:, None] * m)
    first = np.clip(np.ceil((middle - wide) * PADDED / RATE).astype(int), lo, hi) - lo
    after = np.clip(np.floor((middle + wide) * PADDED / RATE).astype(int) + 1, lo, hi) - lo
    counts, row, used = np.zeros((n, hi - lo + 1), np.int32), np.arange(n)[:, None], (m * freq[:, None] < 6000).astype(np.int32)
    np.add.at(counts, (row, first), used)
    np.add.at(counts, (row, after), -used)
    power = long[:, lo:hi] ** 2
    share = (power * (counts.cumsum(1)[:, :-1] > 0)).sum(1) / (power.sum(1) + 1e-12)
    strong = salience(long, np.c_[midi, np.broadcast_to(PITCHES, (n, len(PITCHES)))])
    return {"picture": picture.astype(np.float16), "envelope": envelope.astype(np.float16), "share": share, "off": off,
            "level": 20 * np.log10(np.sqrt((long ** 2).sum(1)) + 1e-9), "strong": strong}


def clips(sound, seconds, midi):
    """Of each note that starts at these moments, in arrays: "picture" (8 moments x OVERTONES x CENTS), "envelope" (3 moments x
    48 bands), "share" of the sound that is the note's overtones, "level": how loud it is in dB, "off": cents it is out of tune,
    "strong": how strongly it sounds, and each of PITCHES."""
    seconds, midi = np.asarray(seconds, float), np.asarray(midi)
    made = _side_by_side(lambda i: _some(sound, seconds[i:i + 32], midi[i:i + 32]), range(0, len(midi), 32))
    return {k: np.concatenate([m[k] for m in made]) for k in made[0]}


def clip(sound, second, midi):
    """(picture, envelope, {"share", "level", "off"}) of one note; see `clips`."""
    made = clips(sound, [second], [midi])
    return made["picture"][0], made["envelope"][0], {k: float(made[k][0]) for k in ("share", "off", "level")}


def clear(strong, midi, others):
    """How strongly a note sounds against the strongest pitch that nobody plays then. `strong`: of `clips`."""
    return float(strong[0] / (strong[1:][~np.isin(PITCHES, [midi, *others])].max() + 1e-9))


def clearness(sound, second, midi, others):
    """The same, straight from the recording."""
    return clear(salience(spectra(sound, [second + 0.12], LONG), np.r_[midi, PITCHES][None])[0], midi, others)


def overlap(midi, others):
    """OVERTONES x CENTS: 1 where an overtone of another note lies on this note's picture."""
    if not len(others):
        return np.zeros((OVERTONES, len(CENTS)), np.float16)
    mine = 1200 * np.log2(np.arange(1, OVERTONES + 1))[:, None] + CENTS + 100 * midi
    theirs = (1200 * np.log2(np.arange(1, 41)) + 100 * np.array(others)[:, None]).ravel()
    return np.exp(-(np.abs(mine[..., None] - theirs).min(-1) / 25) ** 2).astype(np.float16)


def neighbours(midi, others):
    """61 numbers: how many notes sound with it, by their distance in semitones (-30 to 30)."""
    out = np.zeros(61, np.float16)
    for other in others:
        out[int(np.clip(other - midi, -30, 30)) + 30] += 1
    return out
