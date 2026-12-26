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
    if mode.startswith(("roles", "main", "small", "sum-small")):
        from .roles import predict
        _, other, main = predict(mode.replace("main", "roles"), song, raw, net, band, alone).T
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
