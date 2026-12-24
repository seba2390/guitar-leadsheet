"""Finds the guitar's tuning and capo from what is heard.

Three things give them away, and what is usual counts too, as a song seldom settles it alone:

* the notes: guitarists play what lies well under the hand, and open strings ring. A network looks at which
  notes sound together and after each other, and says how much that looks like a guitar in standard, drop or
  open tuning. It is asked the same for every place the strings may have been moved to, by tuning down or a
  capo. It learned from thousands of tabs of the SynthTab collection, with the noise a listener adds;
* the lowest notes: nothing sounds below the lowest string, and that string is often heard open. A bass plays
  there too, and its overtones end up in what is left of the recording without it. So a low note counts for the
  guitar only if it is strong enough there, next to the bass;
* the sort of song: capos go with light, high playing, low tunings with heavy, low playing.

How much each counts was learned from the train songs (benchmark/train_tuning.py).

A recording can't tell a guitar tuned down with a capo from one that isn't. What is found is what the open
strings sound; a guitar that sounds higher than standard is said to have a capo.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import erf

from .separate import LOW_RATE as RATE
from .tuning import STANDARD, Guitar

WEIGHTS = Path(__file__).with_name("data") / "tuning.npz"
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

def shares(rows, low):
    """For notes between LOW and HIGH: how much of the first two partials the guitar's side has, 0-1. `low`: (sound
    without voice, drums and bass, the bass, how much faster the notes' clock is and their pitch lower)."""
    rest, bass, faster = low
    n, at = np.arange(WINDOW), ((rows[:, 0] / faster + 0.03) * RATE).astype(int)
    out = np.zeros(len(rows))
    for p in np.unique(rows[:, 2]):
        k = np.flatnonzero(rows[:, 2] == p)
        when, partials = at[k].clip(0, max(len(rest) - WINDOW - 1, 0))[:, None] + n, []
        for x in (rest, bass):
            sound, best = x[when] * np.hanning(WINDOW), 0
            for off in (-0.3, 0, 0.3):  # semitones
                tone = 440 * faster * 2 ** ((p - 69 + off) / 12) * np.arange(1, 3)[:, None]
                best = np.maximum(best, abs(sound @ np.exp(-2j * np.pi * tone * n / RATE).T))
            partials.append(best)
        out[k] = (partials[0] / (partials[0] + partials[1] + 1e-9)).min(1)
    return out


def lowest(rows, low=None):
    """How often the guitar plays each pitch below HIGH, per thousand notes. Without `low` every note is taken for its own."""
    many, rows = max((rows[:, 3] > COUNTED).sum(), 1), rows[(rows[:, 2] >= LOW) & (rows[:, 2] < HIGH)]
    share = shares(rows, low) if low is not None and len(low[0]) > WINDOW + 1 else np.ones(len(rows))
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


def chances(rows, low, net):
    """How likely each of GUITARS is."""
    s = weigh(looks(rows, net), strings_heard(*lowest(rows, low)), sort_of_song(rows), net)
    return np.exp(s - np.logaddexp.reduce(s))


def table(notes):
    return np.array([(n["start"], n["end"], n["pitch"], n["conf"]) for n in notes], float).reshape(-1, 4)


def find(notes, low=None, path=None):
    """The Guitar. `notes`: every note heard, with "conf", its chance of being the guitar's; `low`: see `shares`."""
    if len(notes) < FEW:
        return Guitar()
    return GUITARS[int(chances(table(notes), low, load(path or WEIGHTS)).argmax())][2]
