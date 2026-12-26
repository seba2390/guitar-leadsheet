"""Beats, downbeats, meter and tempo from madmom's RNN activations.

The DBN tracks beats and bar positions jointly for each candidate bar length;
the meter is the bar length it prefers. Compound meters (6/8, 9/8, 12/8) are
told from simple ones by how each beat divides: in threes or in twos.
"""
import hashlib

import numpy as np

from .. import DATA
from ..sound import features
from . import bartrack

AUTO = ("auto", "auto+odd")  # the same since odd meters are always looked for; older settings have the second
METERS = {"2/4": [2], "3/4": [3], "4/4": [4], "5/4": [5], "6/8": [2], "7/4": [7], "12/8": [4], "9/8": [3]}


def track(act, options=None, keep=None):
    """`keep`: a folder where the tracker's answers are kept; they only depend on `act` and the
    bars and tempos it may choose from."""
    options = options or {}
    choice = options.get("meter", "auto")
    bars = METERS.get(choice, [3, 4, 5, 7])
    min_bpm = float(options.get("min_bpm", 55))
    max_bpm = float(options.get("max_bpm", 215))
    asked = (bars, min_bpm, max_bpm)
    if keep is None:
        tracked = bartrack.beats(act, *asked)
    else:
        name = hashlib.sha1(np.asarray(act).tobytes() + repr(asked).encode()).hexdigest()[:16]
        tracked = features._cache_npz(keep / f"feat_beats_{name}.npz", lambda: {"beats": bartrack.beats(act, *asked)})["beats"]
    if len(tracked) < 4:
        # too short or silent: fall back to an even grid at 100 BPM
        dur = len(act) / 100.0
        beats = np.arange(0.0, max(dur, 2.4), 0.6)
        pos = (np.arange(len(beats)) % 4) + 1
        tracked = np.stack([beats, pos], 1)
    beats = tracked[:, 0]
    pos = tracked[:, 1].astype(int)
    bpb = int(pos.max())
    regrouped = None
    if bpb == 3 and choice in AUTO:
        regrouped = regroup(act, beats, pos, float(options.get("half_bar", 0.6)), float(options.get("alternate", 0.15)))
    if regrouped is not None:
        beats, pos, bpb = regrouped
    in_two = bpb == 2 and regrouped is not None
    ibi = float(np.median(np.diff(beats)))
    # the tracker needs a beat or two to lock on: extend the grid back to the start
    # (and on to the end) so the first and last chords have beats too
    dur = len(act) / 100.0
    pre_b, pre_p = [], []
    b, p = beats[0], pos[0]
    while b - ibi >= -0.6 * ibi * 0.5:
        b -= ibi
        p = bpb if p == 1 else p - 1
        pre_b.insert(0, max(b, 0.0))
        pre_p.insert(0, p)
    post_b, post_p = [], []
    b, p = beats[-1], pos[-1]
    while b + ibi <= dur - 0.25 * ibi:
        b += ibi
        p = 1 if p == bpb else p + 1
        post_b.append(b)
        post_p.append(p)
    beats = np.concatenate([pre_b, beats, post_b])
    pos = np.concatenate([pre_p, pos, post_p]).astype(int)
    # downbeat strength at each beat: the downbeat activation's peak near it
    strength = []
    for b in beats:
        i = int(round(b * 100))
        w = act[max(i - 4, 0): i + 5, 1]
        strength.append(float(w.max()) if len(w) else 0.0)
    strength = np.asarray(strength)
    strength = np.log(strength + 0.02) - np.log(0.5)
    first = int(np.argmax(pos == 1)) if (pos == 1).any() else 0
    sub = subdivision(act, beats)
    label, unit, bpm = f"{bpb}/4", 4, 60.0 / ibi
    # Compound (6/8, 12/8) when beats split in three evenly. Swing also puts
    # weight on the last third but little on the middle one: that stays 4/4.
    compound = in_two or choice in ("6/8", "9/8", "12/8") or (
        choice in AUTO and sub["triplet"] > 0.62 and sub["even"] > 0.6
        and bpb != 3)  # 9/8 is rare: three beats in triplets are nearly always a 3/4 with swing
    feel = "straight"
    shuffle_bpm = float(options.get("shuffle_bpm", 95))
    if compound and not in_two and choice in AUTO and 60.0 / ibi >= shuffle_bpm:
        # a fast beat split in three is written 4/4 with a shuffle feel; 12/8 and
        # 6/8 are for slow triplet music (ballads, slow blues)
        compound, feel = False, "shuffle"
    if compound:
        label, unit, feel = f"{bpb * 3}/8", 8, "compound"
    elif feel == "straight" and sub["triplet"] > 0.6:
        feel = "swing"
    return {"beats": beats.tolist(), "beat_pos": pos.tolist(), "beats_per_bar": bpb,
            "first_downbeat": first, "downbeat_strength": strength.tolist(),
            "bpm": round(bpm, 1), "meter": label, "beat_unit": unit,
            "swing": sub["swing"], "triplet": sub["triplet"], "feel": feel}


def regroup(act, beats, pos, half_bar=0.6, alternate=0.15):
    """6/8 that was tracked in threes: (beats, positions, beats in a bar) in two, or None when it is 3/4 after all.

    Either the bar is right, but there is as much going on halfway through it as on beats two and
    three, where a waltz has nothing; or what was tracked are the eighths, so that each "bar" is one
    beat, and then every other one is stronger. (Six eighths can be a slow waltz too: then the third
    and fifth are stronger than the fourth.)"""
    bars = beats[pos == 1]
    if len(bars) < 8:
        return None

    def peak(x, times):
        at = np.round(np.asarray(times) * 100).astype(int)
        return np.array([x[max(i - 3, 0): i + 4].max(initial=0.0) for i in at])

    both, length = act[:, 0] + act[:, 1], np.diff(bars)
    half, third = (np.mean(peak(both, bars[:-1] + f * length)) for f in (1 / 2, 1 / 3))
    third = (third + np.mean(peak(both, bars[:-1] + 2 / 3 * length))) / 2
    if half > half_bar * third:
        new = np.sort(np.concatenate([bars, bars[:-1] + length / 2]))
        return new, np.arange(len(new)) % 2 + 1, 2
    strong = peak(act[:, 1], bars)
    even, odd = np.median(strong[::2]), np.median(strong[1::2])
    if np.median(length) < 60 / 45 and abs(even - odd) > alternate * (even + odd):
        first = int(odd > even)
        a = bars[first:-2:2]
        long = bars[first + 2::2][:len(a)] - a
        second, middle, third = (np.mean(peak(both, a + f * long)) for f in (1 / 3, 1 / 2, 2 / 3))
        if (second + third) / 2 > 1.2 * middle:
            new = np.sort(np.concatenate([a, a + long / 3, a + 2 * long / 3]))
            return new, np.arange(len(new)) % 3 + 1, 3
        return bars, (np.arange(len(bars)) + first) % 2 + 1, 2
    return None


def subdivision(act, beats):
    """How beats divide: the share of between-beat activity at 1/3 and 2/3 of the
    beat (triplets) against 1/2 (duplets), from the beat activation itself."""
    a = act[:, 0] + act[:, 1]
    if len(beats) < 4:
        return {"triplet": 0.0, "swing": 0.0, "even": 0.0}
    grid = np.linspace(0, 1, 13)[:-1]
    prof = np.zeros(12)
    for b0, b1 in zip(beats[:-1], beats[1:]):
        idx = np.clip(np.round((b0 + grid * (b1 - b0)) * 100).astype(int), 0, len(a) - 1)
        prof += a[idx]
    prof /= len(beats) - 1
    trip = prof[4] + prof[8]
    dup = prof[6] * 2
    swing = float(prof[8] / (prof[6] + prof[8] + 1e-6))
    return {"triplet": float(trip / (trip + dup + 1e-6)), "swing": swing,
            "even": float(prof[4] / (prof[8] + 1e-6))}


# ---- choosing the beat level: the tracker's tempo or a related one

# tempos to try against the tracker's: half and double. (2:3 and 3:4 grids
# added nothing on GuitarSet and broke the meter of songs in 6/8 and 3/4.)
TEMPO_RATIOS = (0.5, 2.0)
TEMPO_MODEL = DATA / "tempo_choice.json"


def grid_features(act, beats, notes, phases, bpb, bpm, ratio):
    """What tells a right beat grid from a too-fast or too-slow one: tempo, how
    many strums fall per beat and where, the beat activation on and between the
    beats, how the beat divides, and how well the chords fit the grid's bars.
    `phases`: per bar phase, (Viterbi total, chord changes, share on a downbeat)."""
    beats = np.asarray(beats, float)
    a = act[:, 0] + act[:, 1]
    idx = np.clip(np.round(beats * 100).astype(int), 0, len(a) - 1)
    peak = float(np.mean([a[max(i - 3, 0): i + 4].max() for i in idx]))
    mids = np.clip(((beats[:-1] + beats[1:]) / 2 * 100).astype(int), 0, len(a) - 1)
    mid = float(np.mean([a[max(i - 3, 0): i + 4].max() for i in mids]))
    on = np.sort([n["start"] for n in notes])
    strums = on[np.insert(np.diff(on) > 0.04, 0, True)] if len(on) else on
    per_beat = len(strums[(strums >= beats[0]) & (strums <= beats[-1])]) / max(len(beats) - 1, 1)
    frac = []
    for t in strums:
        j = np.searchsorted(beats, t) - 1
        if 0 <= j < len(beats) - 1:
            frac.append((t - beats[j]) / (beats[j + 1] - beats[j]))
    frac = np.asarray(frac)
    half = float(np.mean(np.abs(frac - 0.5) < 0.1)) if len(frac) else 0.0
    on_beat = float(np.mean((frac < 0.1) | (frac > 0.9))) if len(frac) else 0.0
    sub = subdivision(act, beats)
    n = len(beats)
    best = max(phases, key=lambda p: p[0])
    lb = np.log2(bpm / 120)
    return [lb, lb * lb, float(ratio == 1.0), np.log2(ratio), np.log2(max(per_beat, 0.2)), half, on_beat,
            mid, peak, sub["triplet"], min(sub["even"], 5), best[0] / n, best[2],
            best[1] / max(n / bpb, 1), float(bpb == 3)]


def tempo_model():
    """The fitted grid chooser, or None."""
    import json
    return json.loads(TEMPO_MODEL.read_text()) if TEMPO_MODEL.exists() else None


def grid_score(model, x):
    z = (np.asarray(x) - np.asarray(model["mu"])) / np.asarray(model["sd"])
    return float(z @ np.asarray(model["coef"]) + model["intercept"])

