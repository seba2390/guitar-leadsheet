"""The name of the chord on every beat, learned from songs whose tab names them.

Two steps:

* a little network, learned (benchmark/train_chords.py), weighs everything heard on a beat and
  around it: the chord networks, the notes, the bass and the rules' own scores (`chords`). It sees
  each of the 12 roots the same way, with every note counted from that root, so that a song in C
  also teaches it about songs in E;
* a tab keeps to one name for a chord, so whether it has a seventh is decided once for the whole song,
  from all the places it sounds.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import chords

WEIGHTS = Path(__file__).with_name("data") / "chords.npz"
NAMES = ("", "7", "maj7", "m", "m7", "other")  # "other": sus, dim, aug, sixths and power chords
OTHER, NONE = 5, 12 * len(NAMES)               # the last name; the place of "no chord" after 12 roots x names
SIDES = ((0, 1, 2), (3, 4))                    # the names with a major third, and with a minor one
COST = {"change_down": 0.5, "change_mid": 1.0, "change_off": 2.0}  # of a new chord on beat 1, mid-bar, elsewhere
ENOUGH = 0.4                                   # how sure lv-chordia must be of a seventh, 0 to 1
REACH = 4                                      # beats the network looks back and ahead


def _name_of(quality):
    intervals = set(chords.QUALITIES[quality][0])
    third = "" if 4 in intervals else "m" if 3 in intervals else None
    if third is None or 7 not in intervals or 9 in intervals and 10 not in intervals and 11 not in intervals:
        return OTHER
    name = third + chords.SEVENTH[quality]
    return NAMES.index(name) if name in NAMES else OTHER


KIND = np.array([_name_of(q) for q in chords.QNAMES])  # which of NAMES each quality counts as


def _by_root(x):
    """(beats, 12 pitch classes) -> (beats, 12 roots, 12 semitones above the root)."""
    return x[:, (np.arange(12)[:, None] + np.arange(12)) % 12]


def _classes(x, lowest):
    """(beats, pitches from `lowest` up) -> (beats, 12 pitch classes)."""
    out = np.zeros((len(x), 12))
    np.add.at(out.T, (np.arange(x.shape[1]) + lowest) % 12, x.T)
    return out


def _bass(x, lowest):
    """The pitch class of each beat's lowest clear note, as a 1 among 12."""
    out = np.zeros((len(x), 12))
    clear = x > 0.25 * np.maximum(x.max(1, keepdims=True), 1e-3)
    at = np.flatnonzero(clear.any(1))
    out[at, (clear[at].argmax(1) + lowest) % 12] = 1
    return out


def _played(notes, intervals):
    """(beats, 128 pitches): the share of each beat that each pitch sounds."""
    out = np.zeros((len(intervals), 128))
    for n in notes:
        first, last = np.searchsorted(intervals[:, 1], n["start"]), np.searchsorted(intervals[:, 0], n["end"])
        a, b = intervals[first:last].T
        out[first:last, n["pitch"]] += np.maximum(np.minimum(n["end"], b) - np.maximum(n["start"], a), 0) / (b - a)
    return out


def hear(intervals, net, scores, nscore):
    """Everything known about each beat. `net`: the networks' outputs (engine.listen), `scores` and
    `nscore`: the rules' (chords.pooled). "x": what the network reads, (beats, 12 roots, clues); "beats":
    how long each lasts; "seventh": lv-chordia's (none, 7, b7, bb7)."""
    over = lambda times, values: np.array([chords._mean_over(times, values, a, b) for a, b in intervals])
    crf = over((np.arange(len(net.crf)) + 0.5) / 10, net.crf)
    chroma = np.roll(over((np.arange(len(net.chroma)) + 0.5) / 10, net.chroma), 9, 1)
    lv_times = np.arange(len(net.lv["triad"])) / net.lv["fps"]
    triad, seventh = np.log(over(lv_times, net.lv["triad"]) + 1e-3), over(lv_times, net.lv["seventh"])
    heard = over(net.guitar["times"], net.guitar["note"])
    rules = np.stack([scores[:, :, KIND == k].max(2) for k in range(len(NAMES))], 2)
    top = np.maximum(rules.max((1, 2)), nscore)
    rules, silent = np.clip(rules - top[:, None, None], -10, 0), np.clip(nscore - top, -10, 0)

    notes = _classes(heard ** 1.5, 21)
    notes = notes / (notes.sum(1, keepdims=True) + 0.05)
    chroma = chroma / (chroma.sum(1, keepdims=True) + 0.1)
    events = np.minimum(_classes(_played(net.guitar["notes"], intervals), 0), 1)
    band = [_played([n for n in net.second or () if n["guitar"] == g], intervals) for g in (True, False)]
    same = lambda *columns: np.repeat(np.stack(columns, 1)[:, None], 12, 1)  # what does not depend on the root
    x = np.concatenate([
        *(_by_root(np.clip(np.roll(crf[:, k:k + 12], 9, 1), -8, 0)) / 4 for k in (0, 12)),
        *(_by_root(triad[:, k:k + 12]) / 4 for k in range(1, 73, 12)),
        same(*np.log(seventh + 1e-2).T / 2, triad[:, 0] / 4, np.clip(crf[:, 24], -8, 0) / 4, silent / 4),
        _by_root(notes) * 2, _by_root(_bass(heard, 21)), _by_root(chroma) * 2, _by_root(events),
        *(_by_root(np.minimum(_classes(b, 0), 1)) for b in band), _by_root(_bass(band[0] + band[1], 0)),
        same(np.full(len(intervals), float(net.second is not None))),
        rules / 4, _by_root(rules.max(2)) / 4], 2)
    return {"x": x.astype(np.float32), "beats": intervals[:, 1] - intervals[:, 0], "seventh": seventh}


@lru_cache(maxsize=6)
def load(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def judge(x, model):
    """The log-probability of every root and name, and last of no chord, on every beat: the mean of the
    model's networks (benchmark.train_chords builds the same one to train it)."""
    total = 0
    for net in range(len(model["in_w"])):
        w = {k: model[k][net] for k in ("in_w", "in_b", "near_w", "near_b", "mix_w", "mix_b", "name_w", "name_b")}
        first = np.maximum(x @ w["in_w"].T + w["in_b"], 0)
        wide = np.pad(first, ((REACH, REACH), (0, 0), (0, 0)))
        near = sum(wide[k:k + len(x)] @ w["near_w"][:, :, k].T for k in range(2 * REACH + 1)) + w["near_b"]
        mixed = np.maximum(np.concatenate([first, np.maximum(near, 0)], 2) @ w["mix_w"].T + w["mix_b"], 0)
        out = mixed @ w["name_w"].T + w["name_b"]  # one for each name, and one for no chord
        out = np.concatenate([out[:, :, :-1].reshape(len(x), -1), out[:, :, -1].mean(1, keepdims=True)], 1)
        out = np.exp(out - out.max(1, keepdims=True))
        total = total + out / out.sum(1, keepdims=True)
    return np.log(total / len(model["in_w"]) + 1e-7)


def follow(logp, beat_pos, bpb):
    """The best sequence of places in `judge`'s table, where a new chord has its cost."""
    middle = bpb // 2 + 1 if bpb % 2 == 0 else None
    best, back = logp[0].copy(), np.zeros(logp.shape, int)
    for i in range(1, len(logp)):
        cost = COST["change_down" if beat_pos[i] == 1 else "change_mid" if beat_pos[i] == middle else "change_off"]
        top = int(best.argmax())
        new = best[top] - cost > best
        back[i] = np.where(new, top, np.arange(len(best)))
        best = np.where(new, best[top] - cost, best) + logp[i]
    path = [int(best.argmax())]
    for i in range(len(logp) - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return np.array(path[::-1])


def with_sevenths(path, heard):
    """The path with one name per root and third: with a seventh when lv-chordia, over all the places
    the chord sounds, gives it more than ENOUGH."""
    path = path.copy()
    for root in range(12):
        for plain, flat, *sharp in SIDES:
            at = np.isin(path, root * len(NAMES) + np.array([plain, flat, *sharp]))
            if at.any():
                _, seventh, minor_seventh, _ = np.average(heard["seventh"][at], 0, heard["beats"][at])
                likely, best = max([(minor_seventh, flat), *((seventh, k) for k in sharp)])
                path[at] = root * len(NAMES) + (best if likely > ENOUGH else plain)
    return path


def name(heard, beat_pos, bpb, weights=None):
    """[(root, one of NAMES)] for every beat, (None, None) where there is no chord."""
    logp = judge(heard["x"], load(weights or WEIGHTS))
    path = with_sevenths(follow(logp, beat_pos, bpb), heard)
    return [(None, None) if k == NONE else (int(k) // len(NAMES), NAMES[k % len(NAMES)]) for k in path]
