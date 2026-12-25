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


def spectrum(sound, second, size=SHORT):
    """How loud each frequency is around this moment."""
    window = np.hanning(size)
    first, piece = int(round(second * RATE)) - size // 2, np.zeros(size)
    lo, hi = max(first, 0), min(first + size, len(sound))
    if hi > lo:
        piece[lo - first:hi - first] = sound[lo:hi]
    return np.abs(np.fft.rfft(piece * window, PADDED)) / window.sum() * 2


def level(spec, freq):
    """The spectrum at any frequencies, between its lines too."""
    line = np.asarray(freq) * PADDED / RATE
    i = np.minimum(line.astype(int), len(spec) - 2)
    return np.where(line < len(spec) - 1, spec[i] * (1 - line + i) + spec[i + 1] * (line - i), 0.0)


def salience(spec, midi, overtones=8):
    """How strongly each pitch sounds: the sum of its overtones, the higher ones counting less."""
    k = np.arange(1, overtones + 1)
    freq = hertz(midi)[..., None] * k
    best = np.max([level(spec, freq * 2 ** (c / 1200)) for c in (-20, 0, 20)], 0)
    return (best ** 0.5 * 0.84 ** (k - 1)).sum(-1)


def attack(sound, second, midi, reach=0.09):
    """(when the note's own overtones rise most near this moment, how many dB they rise there)"""
    times = second + np.arange(-reach, reach + 0.001, 0.012)
    freq = hertz(midi) * np.arange(1, 7)
    loud = []
    for t in np.r_[times - 0.045, times + 0.045]:
        spec = spectrum(sound, t, 2048)
        loud.append(np.log10(np.max([level(spec, freq * 2 ** (c / 1200)) for c in (-25, 0, 25)], 0) ** 2 + 1e-9).mean() * 10)
    loud = np.array(loud)
    rise = loud[len(times):] - loud[:len(times)] - 3 * np.abs(times - second) / reach
    best = int(rise.argmax())
    return float(times[best]), float(rise[best])


def _decibels(x):
    """0 (silence) to 1 (the loudest)"""
    return np.clip(20 * np.log10(x / (x.max() + 1e-9) + 1e-9), -FLOOR, 0) / FLOOR + 1


def clip(sound, second, midi):
    """(picture: 8 moments x OVERTONES x CENTS, envelope: 3 moments x 48 bands, {"share": of the sound that is this
    note's overtones, "level": how loud it is in dB, "off": cents it is out of tune}) of the note that starts here."""
    long = spectrum(sound, second + 0.12, LONG)
    freq, tries, k = hertz(midi), np.arange(-60, 61, 4.0), np.arange(1, 7)
    off = float(tries[np.argmax([(level(long, freq * k * 2 ** (c / 1200)) ** 0.5 * 0.8 ** k).sum() for c in tries])])
    freq = freq * 2 ** (off / 1200)
    where = freq * np.arange(1, OVERTONES + 1)[:, None] * 2 ** (CENTS / 1200)
    picture = _decibels(np.stack([level(spectrum(sound, second + t), where) for t in MOMENTS] + [level(long, where)]))
    edges = (BANDS * PADDED / RATE).astype(int)
    envelope = _decibels(np.array([[spec[a:max(b, a + 1)].max() for a, b in zip(edges, edges[1:])] for spec in
                                   (spectrum(sound, second + MOMENTS[0]), spectrum(sound, second + 0.05), long)]))
    lo, hi = int(60 * PADDED / RATE), int(6000 * PADDED / RATE)
    lines, own = np.arange(len(long)) * RATE / PADDED, np.zeros(len(long), bool)
    for n in range(1, 41):
        if n * freq < 6000:
            own |= np.abs(lines - n * freq * (1 + 0.00005 * n * n)) < max(16, 0.012 * n * freq)
    power = long[lo:hi] ** 2
    known = {"share": float(power[own[lo:hi]].sum() / (power.sum() + 1e-12)), "off": off,
             "level": float(20 * np.log10(np.sqrt((long ** 2).sum()) + 1e-9))}
    return picture.astype(np.float16), envelope.astype(np.float16), known


def clearness(sound, second, midi, others):
    """How strongly the note sounds against the strongest pitch that nobody plays then."""
    spec = spectrum(sound, second + 0.12, LONG)
    free = ~np.isin(PITCHES, [midi, *others])
    return float(salience(spec, np.array([midi]))[0] / (salience(spec, PITCHES)[free].max() + 1e-9))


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
