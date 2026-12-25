"""More clues to the tuning, from what slack strings, open strings and the guitar's body do to the sound.

* a slack string is pulled sharp when it is struck, and falls back within a tenth of a second or two;
* open strings hum on, softly, between the notes and when others are struck;
* the body rings at the same frequencies whatever the tuning, so a capo changes how the strings lie to it;
* a shortened or slack string is stiffer than an open one of the same pitch.

python -m models.tuningnet.more_clues --jobs 40"""
import argparse
from multiprocessing import Pool

import numpy as np

from benchmark import run
from leadsheet.guitar import stretch, tuningfinder
from leadsheet.sound import separate
from . import clues, vote
from .clues import PITCH, SURE, by_pitch
from .spectra import FOLDER, LOWEST, PER

OPENS, GROUPS = vote.OPENS, tuningfinder.GROUPS


def slope(sound, rate, second, hertz):
    """cents that the note falls from just after the attack to a fifth of a second later, from its partials' phases"""
    size, hop = int(.05 * rate), int(.006 * rate)
    window, n = np.hanning(size), np.arange(size)
    found, weigh = [], []
    for k in (1, 2, 3, 4, 5):
        if hertz * k > .45 * rate:
            break
        turn = np.exp(-2j * np.pi * hertz * k * n / rate) * window
        at = []
        for t in (.03, .20):
            a = int((second + t) * rate)
            if a < 0 or a + size + hop > len(sound):
                return None
            u, v = sound[a:a + size] @ turn, sound[a + hop:a + hop + size] @ turn
            off = np.angle(v * np.conj(u) * np.exp(-2j * np.pi * hertz * k * hop / rate)) / (2 * np.pi * hop / rate)
            at.append((off / (hertz * k), min(abs(u), abs(v))))
        cents = [1200 * np.log2(max(1 + a[0], .5)) for a in at]
        if max(map(abs, cents)) < 60:
            found.append(cents[0] - cents[1])
            weigh.append(min(a[1] for a in at))
    return np.average(found, weights=weigh) if found and sum(weigh) > 0 else None


def with_groups(numbers):
    """numbers that say something of the whole song, for each sort of tuning"""
    return (GROUPS[:, 1:, None] * np.asarray(numbers)[None, None]).reshape(len(OPENS), -1)


def droops(rows, sound, rate, faster):
    got = []
    for start, _, pitch, _ in rows:
        if 28 <= pitch < 66:
            s = slope(sound, rate, start / faster, 440 * faster * 2 ** ((pitch - 69) / 12))
            if s is not None:
                got.append((int(pitch), np.clip(s, -25, 25)))
    if len(got) < 20:
        return np.zeros((len(OPENS), 3 + 8))
    p, s = np.array(got).T
    count = np.bincount(p.astype(int) - LOWEST, minlength=len(PITCH))
    mean = np.bincount(p.astype(int) - LOWEST, s - np.median(s), len(PITCH)) / (count + 4)
    low = np.array([s[(p >= o[0]) & (p < o[0] + 6)].mean() if ((p >= o[0]) & (p < o[0] + 6)).sum() > 4 else np.median(s) for o in OPENS]) - np.median(s)
    return np.c_[low, by_pitch(mean, OPENS[:, 0]), by_pitch(mean, OPENS).mean(1), with_groups([np.median(s) / 5, s[p < 47].mean() / 5 if (p < 47).sum() > 4 else 0])]


def hum(rows, x, step, faster):
    """what stays in each pitch's line when the song is quiet, and when only other notes sound"""
    lines = x.reshape(3, len(PITCH), PER, -1)[0]
    lines = lines[:, 1] - np.maximum(lines[:, 0], lines[:, 2]) * .5
    beside = .5 * (np.roll(lines, 1, 0) + np.roll(lines, -1, 0))
    out_ = lines - beside
    loud = x[0].max(0)
    active = loud > np.percentile(loud, 5)
    n = x.shape[2]
    heard = np.zeros((len(PITCH), n), bool)
    for start, end, pitch, _ in rows:
        a, b = int(start / faster / step), int(end / faster / step) + 12
        for up in (-24, -19, -12, 0, 12, 19, 24, 28, 31):
            if 0 <= (i := int(pitch) + up - LOWEST) < len(PITCH):
                heard[i, max(a - 2, 0):b] = True
    out = []
    for share in (10, 25, 50):
        out.append(np.percentile(out_[:, active], share, axis=1))
    quiet = active & (loud < np.percentile(loud[active], 25))
    out.append(out_[:, quiet].mean(1) if quiet.any() else np.zeros(len(PITCH)))
    free = ~heard & active
    out.append((out_ * free).sum(1) / (free.sum(1) + 50))                       # nobody wrote a note down there
    signs = []
    for v in out:
        v = v - np.convolve(v, np.ones(9) / 9, "same")
        v = v / (v.std() + 1e-6)
        signs += [by_pitch(v, OPENS).mean(1), by_pitch(v, OPENS[:, 0]), by_pitch(v, OPENS[:, 3:]).mean(1)]
    return np.stack(signs, 1)


def body(x, faster):
    """the broad shape of the sound, in Hz whatever the tuning, and how the lowest strings lie to it"""
    lines = x[0].mean(1)
    k = np.arange(0, len(lines) - 11, 12)                                       # thirds of an octave
    shape = np.array([lines[i:i + 12].mean() for i in k])
    shape = shape - shape.mean()
    soft = np.cos(np.pi * np.arange(1, 6)[:, None] * (np.arange(len(shape)) + .5) / len(shape)) @ shape
    return with_groups(soft)


def stiff(d):
    pitch, curves, sharp = clues.stiffness(d)
    amount = (np.exp(1.5 * curves) * np.arange(stretch.STEPS)).sum(1) / np.exp(1.5 * curves).sum(1)
    weigh = sharp + 1e-3
    mean = lambda k: np.average(amount[k], weights=weigh[k]) if k.sum() > 4 else np.average(amount, weights=weigh)
    usual = np.average(amount, weights=weigh)
    low = np.array([mean((pitch >= o[0]) & (pitch < o[0] + 5)) for o in OPENS]) - usual
    first = np.array([mean(pitch == o[0]) for o in OPENS]) - usual
    return np.c_[low, first, with_groups([(mean(pitch < 47) - 14) / 4, (usual - 14) / 4])]


def of_song(name):
    import soundfile as sf
    from scipy.signal import resample_poly
    with np.load(vote.HEARD / f"{name}.npz") as f:
        d = {k: f[k] for k in ("rows", "P", "O")}
    with np.load(FOLDER / f"{name}.npz") as f:
        x, step, faster = f["x"].astype(np.float32), float(f["step"]), float(f["faster"])
    sound, rate = sf.read(run.RUNS / name / "stems" / "htdemucs" / "mix" / separate.ALONE, dtype="float32", always_2d=True)
    sound, rate = resample_poly(sound.mean(1), 1, 6), rate / 6
    rows = d["rows"][d["rows"][:, 3] > SURE]
    return name, {"pitch drooping after the attack": droops(rows, sound, rate, faster), "open strings humming on": hum(rows, x, step, faster),
                  "the body's shape": body(x, faster), "stiffness of the lowest notes": stiff(d)}


def main():
    from .train import kind
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--jobs", type=int, default=20)
    songs = [{k: d[k] for k in ("id", "opens", "finder", "fold")} for d in vote.songs()]
    with Pool(ask.parse_args().jobs) as pool:
        got = dict(pool.imap_unordered(of_song, [d["id"] for d in songs]))
    signs = {name: np.array([got[d["id"]][name] for d in songs]) for name in got[songs[0]["id"]]}
    np.savez(clues.data.FOLDER / "tuning-more-clues.npz", ids=[d["id"] for d in songs], **{k.replace(" ", "_"): v for k, v in signs.items()})
    truth, kinds = [tuple(d["opens"]) for d in songs], np.array([kind(d["opens"]) for d in songs])
    usually, old = np.repeat(np.log(tuningfinder.USUAL)[None], len(songs), 0), np.array([d["finder"] for d in songs])
    print("--- alone")
    clues.tell("nothing: how usual each tuning is", None, songs, usually, truth, kinds)
    for name, x in signs.items():
        clues.tell(name, x, songs, usually, truth, kinds)
    print("--- added to today's finder")
    before = clues.tell("today's finder", None, songs, old, truth, kinds)
    for name, x in signs.items():
        clues.tell("+ " + name, x, songs, old, truth, kinds, before)


if __name__ == "__main__":
    main()
