"""Automatic train probes. No tab, artist name, or reference clock at inference."""
import numpy as np

from leadsheet.guitar import tab
from leadsheet.notes import dettato, ensemble, guitarnet, notechooser as chooser
from .stems import maps


def augmented(raw, alone):
    # Only frame and attack maps survive in the isolated cache. End at silence
    # rather than borrowing the other stem's offset or velocity.
    guitar, band = alone
    g = guitarnet.notes(dict(guitar, offset=np.zeros_like(guitar["frame"]), velocity=guitar["onset"]), chooser.FAINT)
    d = dettato.notes(dict(band, offset=np.zeros_like(band["frame"])), chooser.FAINTER)
    notes = ensemble._with(raw, chooser.candidates(g, None, d))
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def attack(notes, alone):
    t, p = (np.array([n[k] for n in notes]) for k in ("start", "pitch"))
    g, d = alone
    a = chooser._Map(g["onset"], guitarnet.FPS).most(t, p, 4)
    b = chooser._Map(np.maximum(d["onset"], d["onset2"]), dettato.FPS).most(t, p, 2)
    return np.maximum(a, b)


def repair(raw, net, band, alone):
    # Align attacks to the consensus peak without changing their releases.
    t, p = (np.array([n[k] for n in raw]) for k in ("start", "pitch"))
    offsets = np.arange(-5, 6) * .01
    x = t[:, None] + offsets
    votes = np.zeros_like(x)
    for g, d in ((net, band), alone):
        for onset, fps in ((g["onset"], guitarnet.FPS), (np.maximum(d["onset"], d["onset2"]), dettato.FPS)):
            votes += onset[np.rint(x * fps).astype(int).clip(0, len(onset) - 1), p[:, None] - 21]
    delta = offsets[(votes - 5 * np.abs(offsets)).argmax(1)]
    moved = [dict(n, start=max(0., min(n["end"] - .02, n["start"] + dt))) for n, dt in zip(raw, delta)]
    return sorted(moved, key=lambda n: (n["start"], n["pitch"]))


def stroke(raw, beats, places, alone):
    prob = np.array([n["conf"] for n in raw])
    repeat = chooser.again(raw, prob, beats, places)[:, 1]
    isolated = attack(raw, alone)
    out = []
    for group in tab.groups(raw, .045):
        strength = np.max(prob[group] * isolated[group])
        for i in group:
            # Only rescue a repeated pitch where an isolated attack supports the stroke.
            support = np.sqrt(repeat[i] * isolated[i] * strength)
            q = prob[i] + .4 * (1 - prob[i]) * support
            out.append(dict(raw[i], conf=q))
    return out


def consensus(raw, beats, places, alone, target):
    # Use the other bars only for attacks the role model also hears. A strong
    # isolated attack may still be the only occurrence of that pitch.
    repeated = stroke(raw, beats, places, alone)
    return [dict(n, conf=float(.5 * (n["conf"] + q) + (r["conf"] - n["conf"]) * min(1, q / chooser.KEEP)))
            for n, r, q in zip(raw, repeated, target, strict=True)]


def contrast(raw, beats, places, alone):
    """Trust the isolated view less when it misses most of the clear attacks."""
    q = np.array([n["conf"] for n in raw])
    strength = attack(raw, alone)
    strong = strength[q > .6]
    if not len(strong):
        return raw
    reliability = np.median(strong)
    repeat = chooser.again(raw, q, beats, places)[:, 1]
    # Discount weak isolated attacks, but keep the clear repetitions.
    penalty = reliability * np.clip(1 - strength / .25, 0, 1) * (1 - repeat)
    new = q * (1 - .35 * penalty) + .35 * (1 - q) * repeat * strength
    return [dict(n, conf=float(prob)) for n, prob in zip(raw, new)]


def recurrent(raw, beats, alone):
    """Compare local phrases irrespective of bar phase."""
    t, p, q = (np.array([n[k] for n in raw]) for k in ("start", "pitch", "conf"))
    strength = attack(raw, alone)
    phase = np.interp(t, beats, np.arange(len(beats)))
    grid = np.zeros((4 * len(beats), 88), np.float32)
    np.maximum.at(grid, (np.rint(4 * phase).astype(int), p - 21), q * (.5 + .5 * strength))
    # Compare two beats on either side, omitting the central attack from the lookup.
    padded = np.pad(grid, ((8, 8), (0, 0)))
    context = np.concatenate([padded[8 + i:8 + i + len(grid)] for i in (*range(-8, -1), *range(2, 9))], axis=1)
    context /= np.maximum(np.linalg.norm(context, axis=1, keepdims=True), 1e-6)
    i = np.arange(len(grid))
    at = np.rint(4 * phase).astype(int)
    delta = np.zeros(len(raw))
    for first in range(0, len(grid), 256):
        rows = i[first:first + 256]
        similarity = context[rows] @ context.T
        similarity[np.abs(rows[:, None] - i) <= 16] = 0
        best = np.argsort(-similarity, axis=1)[:, :6]
        here = np.flatnonzero((at >= first) & (at < first + len(rows)))
        local = at[here] - first
        neighbors = best[local]
        support = similarity[local[:, None], neighbors] ** 4
        heard = grid[neighbors, p[here, None] - 21]
        # Silence in very similar repetitions matters, but a unique phrase says nothing.
        delta[here] = ((heard - q[here, None]) * support).sum(1) / (1 + support.sum(1))
    prob = np.clip(q + .5 * delta, 0, 1)
    return [dict(n, conf=float(v)) for n, v in zip(raw, prob)]


def occupied(notes, costs, strings):
    """Joint pitch/string probe: a new attack can displace a ringing note at a cost."""
    adjusted = np.array(costs, dtype=float, copy=True)
    ringing = {}
    for group in tab.groups(notes):
        now = notes[group[0]]["start"]
        frets = np.array([notes[i]["pitch"] for i in group])[:, None] - strings
        on = (frets >= 0) & (frets <= tab.MAX_FRET)
        if not on.any():
            continue
        for s, old in ringing.items():
            left = np.clip((old["end"] - now) / .15, 0, 1)
            adjusted[group, s] += 2 * left * old["conf"] * (frets[:, s] != old["fret"])
        cost = np.where(on, adjusted[group], 1e6)
        prob = np.array([notes[i]["conf"] for i in group])
        worth = (tab.STRAY - cost + cost.min(1, keepdims=True)) * prob[:, None]
        for i, s in tab._in_one_hand(np.where(on, worth, 0), frets):
            ringing[s] = dict(notes[group[i]], fret=frets[i, s])
    return adjusted


def change(mode, song, raw, args, choose):
    net, band, second, beats, places, alone, path = args
    if mode == "repair":
        return repair(raw, net, band, alone)
    if mode == "stroke":
        return stroke(raw, beats, places, alone)
    if mode in ("contrast", "both"):
        return contrast(raw, beats, places, alone)
    if mode == "phrase":
        return recurrent(raw, beats, alone)
    if mode == "balance":
        local = recurrent(raw, beats, alone)
        repeated = stroke(raw, beats, places, alone)
        return [dict(a, conf=.5 * (a["conf"] + b["conf"])) for a, b in zip(local, repeated, strict=True)]
    if mode.startswith(("roles", "main", "small", "sum-small", "joint")):
        from .roles import predict
        kind = mode.replace("main", "roles").replace("joint", "roles")
        _, other, main = predict(kind, song, raw, net, band, alone).T
        if mode.startswith("joint"):
            return consensus(raw, beats, places, alone, main + .1 * other)
        vote = main + (.1 if mode.startswith("main") else .4) * other
        return [dict(n, conf=float(.5 * (n["conf"] + q))) for n, q in zip(raw, vote)]
    if mode == "split":
        ac, el = maps(song, "ac_guitar"), maps(song, "e_guitar")
        combined = tuple({k: np.maximum(a[k], b[k]) for k in a} for a, b in zip(ac, el, strict=True))
        return choose(net, band, second, beats, places, combined, path, -1.)
    if mode == "rivals":
        against = attack(raw, maps(song, "competitors"))
        penalty = np.maximum(against - attack(raw, alone), 0)
        return [dict(n, conf=n["conf"] * (1 - .5 * x)) for n, x in zip(raw, penalty)]
    if mode in ("add", "sum-add"):
        notes, heard = chooser.heard_by_all(net, band, second)
        notes = augmented(notes, alone)
        x = chooser.clues(notes, net, band, second, heard, beats, places, alone)
        trees = chooser.load(path)
        p = chooser.chances(x, trees)
        p = chooser.chances(np.hstack([x, chooser.again(notes, p, beats, places)]), trees, chooser.SECOND)
        return [dict(n, conf=float(q)) for n, q in zip(notes, p)]
    raise ValueError(mode)
