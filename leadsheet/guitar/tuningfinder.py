"""Finds the guitar's tuning and capo from what is heard.

Three things give them away, and what is usual counts too, as a song seldom settles it alone:

* the notes: guitarists play what lies well under the hand, and open strings ring. A network looks at which
  notes sound together and after each other, and says how much that looks like a guitar in standard, drop or
  open tuning. It is asked the same for every place the strings may have been moved to, by tuning down or a
  capo. It learned from thousands of tabs of the SynthTab collection, with the noise a listener adds;
* the lowest notes: nothing sounds below the lowest string, and that string is often heard open. A bass plays
  there too, and its overtones end up in what is left of the recording without it. So a low note counts for the
  guitar only if it is strong enough there, next to the bass, and its overtones say how likely it is the guitar's;
* the sort of song: capos go with light, high playing, low tunings with heavy, low playing.

How much each counts was learned from the train songs (models/tuning/train.py).

A recording can't tell a guitar tuned down with a capo from one that isn't. What is found is what the open
strings sound; a guitar that sounds higher than standard is said to have a capo.
"""
from functools import lru_cache

import numpy as np
from scipy.special import erf

from .. import DATA
from ..sound.separate import LOW_RATE as RATE
from .tuning import STANDARD, Guitar

WEIGHTS = DATA / "tuning.npz"
LOWEST, HIGHEST = -5, 7                    # semitones that all strings may be moved, by tuning down or a capo
PLACES = HIGHEST - LOWEST + 1
KINDS = {"standard": (0, 0, 0, 0, 0, 0), "drop": (-2, 0, 0, 0, 0, 0), "DADGAD": (-2, 0, 0, 0, -2, -2),
         "open D": (-2, 0, 0, -1, -2, -2), "open G": (-2, -2, 0, 0, 0, -2), "double drop": (-2, 0, 0, 0, 0, -2)}
GUITARS = [(kind, by, Guitar(tuple(p + s + by for p, s in zip(STANDARD, steps)), max(by, 0)))
           for kind, steps in KINDS.items() for by in range(LOWEST, HIGHEST + 1)]
# how usual each is: standard tuning first, then half a step down, and capos up to the fifth fret
_MOVED = np.array([.01, .02, .04, .08, .2, .4, .03, .08, .06, .03, .03, .01, .01])
_OPEN_MOVED = np.array([.01, .01, .02, .04, .12, .5, .03, .12, .05, .05, .03, .01, .01])
USUAL = np.concatenate([.8 * _MOVED, .11 * _MOVED, *(w * _OPEN_MOVED for w in (.02, .025, .03, .015))])
FEW = 40                                   # fewer notes than this say nothing

# the network's picture of the notes: pitches from E0 up, moments of STEP seconds
BOTTOM, PITCHES, STEP, LONGEST = 16, 88, 0.16, 4096
REACH, UNDER, TOGETHER = 72, 17, 4         # semitones it looks at, from how far below the lowest string; moments read as one
SURE = 0.28                                # notes at least this likely the guitar's are also shown apart

# the lowest notes: how sure a note must be, and how much of its sound the guitar's rather than the bass's
OWN = ((0.3, 0.1), (0.5, 0.3))
COUNTED = 0.2                              # how sure the notes are that they are counted against
LOW, HIGH = 31, 53
BETWEEN, OVERTONES = (28, 60), 7           # the pitches whose loudness is measured, and how many partials of each
DEEP = 48                                  # below this, the loudness says something of whose a note is
WINDOW = 1024                              # moments of sound at RATE that they are looked up in


# ---- the notes

def picture(rows):
    """4 x PITCHES x moments: what starts and what sounds, each as sure as it is, and where that is above SURE.
    `rows`: start, end, pitch, chance of being the guitar's."""
    start, end = rows[:, 0] - rows[:, 0].min(), rows[:, 1] - rows[:, 0].min()
    n = int(min(end.max() / STEP + 64, LONGEST))
    n = max(n - n % 64, 512)
    a, b, p, sure = (start / STEP).astype(int), np.ceil(end / STEP).astype(int), rows[:, 2].astype(int) - BOTTOM, rows[:, 3]
    k = (a < n) & (p >= 0) & (p < PITCHES)
    a, b, p, sure = a[k], np.maximum(np.minimum(b[k], n), a[k] + 1), p[k], sure[k]
    starts, sounds = np.zeros((PITCHES, n), np.float32), np.zeros((PITCHES, n + 1), np.float32)
    np.maximum.at(starts, (p, a), sure)
    np.add.at(sounds, (p, a), sure)
    np.add.at(sounds, (p, b), -sure)
    sounds = sounds.cumsum(1)[:, :n].clip(0, 1)
    return np.stack([starts, starts > SURE, sounds, sounds > SURE]).astype(np.float32)


def _norm(x, net, name):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * net[name + ".weight"] + net[name + ".bias"]


def _gelu(x):
    return 0.5 * x * (1 + erf(x / np.sqrt(2, dtype=np.float32)))


def looks(rows, net):
    """How much the notes look like each of GUITARS, as the logarithm of a chance."""
    layer = lambda x, name: x @ net[name + ".weight"].T + net[name + ".bias"]
    x, low = picture(rows), STANDARD[0] + LOWEST - UNDER - BOTTOM
    x = x[:, low:low + PLACES + REACH - 1]
    n = x.shape[2] // TOGETHER
    seen = np.lib.stride_tricks.sliding_window_view(x.reshape(4, -1, n, TOGETHER), REACH, 1)  # 4, places, n, together, reach
    seen = seen.transpose(1, 2, 0, 3, 4)
    often = np.lib.stride_tricks.sliding_window_view(np.sqrt(x.mean(2)), REACH, 1).transpose(1, 0, 2)
    whole = layer(often.reshape(PLACES, 1, -1), "i2")
    z = layer(seen.reshape(PLACES, n, -1), "i") + whole
    for k, far in enumerate((1, 2, 4, 8)):  # each moment with those `far` before and after it
        name = f"net.{k}."
        y = np.pad(_norm(z, net, name + "n"), ((0, 0), (far, far), (0, 0)))
        z = z + _gelu(layer(np.concatenate([y[:, :-2 * far], y[:, far:-far], y[:, 2 * far:]], -1), name + "t"))
        z = z + layer(_gelu(layer(_norm(z, net, name + "m"), name + "a")), name + "b")
    weigh = np.where(seen.any((2, 3, 4)), layer(z, "att")[..., 0], -1e4)
    weigh = np.exp(weigh - weigh.max(1, keepdims=True))
    z = np.concatenate([z.mean(1), (z * (weigh / weigh.sum(1, keepdims=True))[..., None]).sum(1), whole[:, 0]], -1)
    says = layer(_gelu(layer(_norm(z, net, "o.0"), "o.2")), "o.5").T.ravel()
    says = says - np.logaddexp.reduce(says)
    return says - np.repeat(np.log(net["shown"]), PLACES)  # it practised on some kinds more than on others


# ---- the lowest notes

def loudness(rows, low):
    """How loud the partials of the notes in BETWEEN are: (guitar's side, bass) x notes x OVERTONES. `low`: (sound without
    voice, drums and bass, the bass, how much faster the notes' clock is and their pitch lower)."""
    rows = rows[among(rows)]
    *sounds, faster = low
    n, at = np.arange(WINDOW), ((rows[:, 0] / faster + 0.03) * RATE).astype(int)
    out = np.zeros((2, len(rows), OVERTONES))
    for p in np.unique(rows[:, 2]):
        k = np.flatnonzero(rows[:, 2] == p)
        when = at[k].clip(0, max(len(sounds[0]) - WINDOW - 1, 0))[:, None] + n
        for x, loud in zip(sounds, out):
            sound = x[when] * np.hanning(WINDOW)
            for off in (-0.3, 0, 0.3):  # semitones
                tone = 440 * faster * 2 ** ((p - 69 + off) / 12) * np.arange(1, OVERTONES + 1)
                heard = abs(sound @ np.exp(-2j * np.pi * tone[:, None] * n / RATE).T) * (tone < 0.48 * RATE)
                loud[k] = np.maximum(loud[k], heard)
    return out


def among(rows):
    return (rows[:, 2] >= BETWEEN[0]) & (rows[:, 2] < BETWEEN[1])


def shares(loud):
    """How much of each note's first two partials the guitar's side has, 0-1."""
    return (loud[0] / (loud.sum(0) + 1e-9))[:, :2].min(1)


def signs(rows, loud):
    """What says whose each of the notes in BETWEEN is: how much of its partials the guitar's side has, how loud they are
    there next to the song's other notes, how sure, long and high the note is."""
    rows = rows[among(rows)]
    guitar, bass = np.maximum(loud, 1e-6)
    band = lambda x, a, b: np.sqrt((x[:, a:b] ** 2).mean(1))
    usual = np.median(guitar[:, :4].max(1)) if len(rows) else 1.0
    share = [band(guitar, a, b) / (band(guitar, a, b) + band(bass, a, b)) for a, b in ((0, 1), (1, 2), (2, 4), (4, 7))]
    chance = rows[:, 3].clip(1e-3, 0.999)
    out = np.stack([*(np.log((x + 0.01) / (1.01 - x)) for x in share),
                    *(np.log(band(guitar, a, b) / usual) for a, b in ((0, 2), (2, 4), (4, 7))),
                    np.log(np.sqrt((guitar[:, [4, 6]] ** 2).mean(1)) / usual),
                    np.log(chance / (1 - chance)), np.minimum(rows[:, 1] - rows[:, 0], 1), (rows[:, 2] - 45) / 5], 1)
    return out.clip(-6, 6)


def told(signs, net):
    """`signs`, evened out, and their squares, as `whose` counts them."""
    x = (signs - net["whose.middle"]) / net["whose.spread"]
    # A nearly silent stem can put a partial's log ratio far outside the
    # training range. Don't extrapolate a quadratic into that tail.
    x[:, :4] = x[:, :4].clip(-3, 3)
    return np.c_[np.ones(len(x)), x, x * x - 1]


def whose(rows, loud, net):
    """`rows` with the chance that each deep note is the guitar's halfway between what it was and what the loudness says."""
    k, rows = np.flatnonzero(among(rows)), rows.copy()
    says, was = told(signs(rows, loud), net) @ net["whose"], rows[k, 3].clip(1e-3, 0.999)
    deep = rows[k, 2] < DEEP
    rows[k[deep], 3] = (1 / (1 + np.exp(-(np.log(was / (1 - was)) + says) / 2)))[deep]
    return rows


def lowest(rows, loud=None):
    """How often the guitar plays each pitch below HIGH, per thousand notes. Without `loud` every note is taken for its own."""
    many, rows = max((rows[:, 3] > COUNTED).sum(), 1), rows[among(rows)]
    share = np.ones(len(rows)) if loud is None else shares(loud)
    k = (rows[:, 2] >= LOW) & (rows[:, 2] < HIGH)
    rows, share = rows[k], share[k]
    count = lambda k: np.bincount(rows[k, 2].astype(int), minlength=HIGH)
    return 1000 * np.mean([count((share > least) & (rows[:, 3] > sure)) for least, sure in OWN], 0) / many, many


def strings_heard(count, many):
    """What the lowest notes say of each guitar: 4 x len(GUITARS). How often its lowest string sounds open, and how often
    something lower, both of all notes and of the notes within an octave of that string."""
    heard, string = np.r_[0, np.cumsum(count)], np.array([g.open[0] for _, _, g in GUITARS])
    between = lambda a, b: heard[np.clip(b, 0, HIGH)] - heard[np.clip(a, 0, HIGH)]
    octave = between(string, string + 12) + 3000 / many
    return np.array([np.log1p(count[string]), np.log1p(between(0 * string, string)),
                     np.log1p(100 * between(string - 5, string) / octave), np.log1p(100 * between(string, string + 1) / octave)])


# ---- the sort of song, and all of it together

def sort_of_song(rows):
    """Notes a second, how long they last, how many lie below a guitar, and how low and high the rest go."""
    sure = rows[rows[:, 3] > SURE]
    sure = sure if len(sure) >= 10 else rows
    return np.array([np.log(len(sure) / max(sure[:, 1].max() - sure[:, 0].min(), 1)),
                     np.log(max(np.median(sure[:, 1] - sure[:, 0]), 0.01)), np.mean(rows[:, 2] < STANDARD[0]),
                     *np.percentile(sure[:, 2], [10, 50, 90]) / 12])


def groups():
    """len(GUITARS) x 5: standard, with a capo, tuned down, drop, open. Drop and open tunings are half one of the first three."""
    out = np.zeros((len(GUITARS), 5))
    for k, (kind, by, _) in enumerate(GUITARS):
        out[k, 0 if by == 0 else 1 if by > 0 else 2] = 1 if kind == "standard" else 0.5
        if kind != "standard":
            out[k, 3 if kind == "drop" else 4] = 1
    return out


GROUPS = groups()


def weigh(says, strings, song, mix):
    """The logarithm of how likely each of GUITARS is, not yet adding up to one."""
    song = ((song - mix["middle"]) / mix["spread"]).clip(-3, 3)
    return mix["says"] * says + np.log(USUAL) + mix["strings"] @ strings + GROUPS @ (mix["group"] + song @ mix["song"])


@lru_cache(maxsize=6)
def load(path=WEIGHTS):
    """The network, and how much everything counts. A model of the five-fold check has only the latter."""
    with np.load(path) as z:
        own = {k: z[k].astype(np.float32) for k in z.files}
    return own if "shown" in own else {**load(WEIGHTS), **own}


def chances(rows, low, net, loud=None):
    """How likely each of GUITARS is. `loud`: `loudness`, where it is known."""
    if loud is None and low is not None and len(low[0]) > WINDOW + 1:
        loud = loudness(rows, low)
    heard = rows if loud is None else whose(rows, loud, net)
    s = weigh(looks(heard, net), strings_heard(*lowest(rows, loud)), sort_of_song(rows), net)
    return np.exp(s - np.logaddexp.reduce(s))


def table(notes):
    return np.array([(n["start"], n["end"], n["pitch"], n["conf"]) for n in notes], float).reshape(-1, 4)


def possible(tuned=None, capo=None):
    """[(which of GUITARS sounds like it, how usual it is, the Guitar)] for a player who said how the strings are `tuned`,
    or where the capo is, or neither. Someone who names a capo has the strings no higher than usual without it."""
    if tuned is None and capo is None:
        return [(k, USUAL[k], guitar) for k, (_, _, guitar) in enumerate(GUITARS)]
    at, out = {(kind, by): k for k, (kind, by, _) in enumerate(GUITARS)}, []
    for k, (kind, by, guitar) in enumerate(GUITARS):
        for fret in range(HIGHEST + 1) if capo is None else (capo,):
            strings = tuple(p - fret for p in guitar.open)
            if strings == tuned if tuned is not None else LOWEST <= by - fret <= 0:
                usual = at[kind, fret if tuned is not None else by - fret]
                out.append((k, USUAL[usual], Guitar(guitar.open, fret)))
    return out


def find(notes, low=None, path=None, tuned=None, capo=None):
    """The Guitar. `notes`: every note heard, with "conf", its chance of being the guitar's; `low`: see `loudness`;
    `tuned`, `capo`: the open strings without a capo, and its fret, where they are known."""
    some = possible(tuned, capo)
    if tuned is not None and capo is not None or len(notes) < FEW or not some:
        capo = capo or 0
        return Guitar(tuple(p + capo for p in tuned or STANDARD), capo)
    which, usual, guitars = zip(*some)
    likely = chances(table(notes), low, load(path or WEIGHTS)) / USUAL
    return guitars[int((likely[list(which)] * usual).argmax())]
