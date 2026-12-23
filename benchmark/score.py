"""How well a lead sheet of a recording agrees with the song's tab: every number from 0 to 1."""
import re

import mir_eval
import numpy as np

from . import catalog, tabs

TIGHT = 0.4          # align.tightness: about 0.7 when lined up well, 0.3 when 50 ms off here and there
VOICE = r"voc|vox|voice|sing|lyric|choir"


HARTE = {
    "": "maj", "m": "min", "5": "(1,5)", "7": "7", "maj7": "maj7", "m7": "min7",
    "m(maj7)": "minmaj7", "6": "maj6", "m6": "min6", "9": "9", "maj9": "maj9", "m9": "min9",
    "6/9": "maj6(9)", "m6/9": "min6(9)", "7(b9)": "7(b9)", "7(#9)": "7(#9)", "13": "13",
    "7(b13)": "7(b13)", "m11": "min11", "11": "11", "dim7": "dim7", "m7(b5)": "hdim7", "dim": "dim",
    "sus4": "sus4", "sus2": "sus2", "7sus4": "sus4(b7)", "aug": "aug", "7(#5)": "aug(b7)",
    "add9": "maj(9)", "m(add9)": "min(9)", "maj7(#11)": "maj7(#11)", "7(#11)": "7(#11)",
    "m7(11)": "min7(11)", "maj13": "maj13", "m13": "min13", "7(b9,b13)": "7(b9,b13)",
    "7(#9,b13)": "7(#9,b13)", "9sus4": "sus4(b7,9)", "maj7sus2": "sus2(7)", "7sus2": "sus2(b7)",
    "7(b5)": "7(b5)", "add(#11)": "maj(#11)", "7(11)": "7(11)", "6sus2": "sus2(6)", "m7(b9)": "min7(b9)",
    "13sus4": "sus4(b7,13)", "9(#11)": "9(#11)",
}


def harte(root, quality, bass=None):
    if root is None:
        return "N"
    q = HARTE.get(quality, "maj")
    lab = f"{catalog.PITCHES[root % 12]}:{q}"
    if bass is not None and bass % 12 != root % 12:
        iv = (bass - root) % 12
        deg = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5",
               8: "b6", 9: "6", 10: "b7", 11: "7"}[iv]
        lab += "/" + deg
    return lab


def view(res):
    """What is scored of the engine's answer."""
    meta = res["meta"]
    tonal = meta["tonality"]
    mode = "minor" if any(m in tonal["mode"] for m in ("Aeolian", "Dorian", "Phrygian", "Locrian")) else "major"
    return {
        "beats": res["beats"], "downbeats": res["downbeats"], "bpm": meta["bpm"],
        "meter": meta["beats_per_bar"], "meter_label": meta["meter"],
        "key": f"{catalog.PITCHES[tonal['tonic']]} {mode}",
        "chords": [(s["start"], s["end"], harte(s["root"], s["quality"], s["bass"])) for s in res["segments"]],
        "shapes": [(s["start"], s["end"], s["shape"]) for s in res["segments"]],
        "notes": res["tab"], "open": tuple(meta.get("open", tabs.STANDARD)), "capo": meta.get("capo", 0),
        "seconds": sum(meta["timings"].values()),
    }


def beats(tab):
    """(beats, bar lines) of the tab in its own seconds; a beat is what is felt, as in songs.csv."""
    found, lines = [], []
    for b in tab.bars:
        n, unit = map(int, b.meter.split("/"))
        count = n // 3 if unit == 8 and n % 3 == 0 else n / 2 if unit == 8 else n * 4 / unit
        found += list(b.start + (b.end - b.start) * np.arange(0, count, 1) / count)
        lines.append(b.start)
    return np.array(found), np.array(lines)


def chords(tab, fit, result):
    known = tabs.sure_chords(tab)
    if known is None or not result["chords"]:
        return {}
    ref = [(max(float(fit(a)), 0.0), max(float(fit(b)), 0.0), x) for a, b, x in known]  # some start before the recording
    ref = [r for r in ref if r[1] - r[0] > 1e-3]
    a = np.array([r[:2] for r in ref])
    a[1:, 0] = a[:-1, 1]
    iv, names = mir_eval.util.adjust_intervals(np.array([c[:2] for c in result["chords"]], float),
                                               [c[2] for c in result["chords"]], a.min(), a.max(), "N", "N")
    iv, r, e = mir_eval.util.merge_labeled_intervals(a, [r[2] for r in ref], iv, names)
    long, out = mir_eval.util.intervals_to_durations(iv), {}
    for name, same in (("root", mir_eval.chord.root), ("majmin", mir_eval.chord.majmin), ("sevenths", mir_eval.chord.sevenths)):
        got = same(r, e)
        if long[got >= 0].sum() > 20:
            out[name] = float(mir_eval.chord.weighted_accuracy(got, long))
    return out


def rhythm(song, tab, fit, result, tight):
    out, kind = {}, catalog.METERS[song.meter]
    if song.meter != "mixed":  # the engine names one time signature
        got = result["meter_label"]
        out["meter"] = float(got == song.meter if kind == "odd" else catalog.METERS.get(got) == kind)
    real = song.bpm / fit.pace
    near = lambda x: abs(result["bpm"] * x / real - 1) <= 0.04
    out["tempo"] = float(near(1))
    out["tempo_level"] = float(any(near(x) for x in (1, 2, 0.5, 3, 1 / 3)))
    if tight:
        ref, lines = beats(tab)
        a, z = fit(0.0), fit(tab.duration)
        inside = lambda x: np.array([t for t in x if a - 0.1 <= t <= z + 0.1])
        out["beat_f"] = float(mir_eval.beat.f_measure(fit(ref), inside(result["beats"]), 0.1))
        out["downbeat_f"] = float(mir_eval.beat.f_measure(fit(lines), inside(result["downbeats"]), 0.1))
    return out


def opens(guitar):
    """What a guitar's open strings sound, lowest first; a capo raises them all."""
    return tuple(p + guitar.capo for p in guitar.tuning)


def tuning(tab, result):
    """The recording can't tell a guitar tuned down with a capo from one that isn't, so what counts is
    what the open strings sound; the frets of the tab follow from that. The capo is scored apart."""
    main = tabs.main_guitar(tab)
    if main is None or not main.notes:
        return {}
    return {"tuning": float(opens(main) == tuple(result["open"])), "capo": float(main.capo == result["capo"])}


def match(fit, ref, est):
    """Pairs (tab note, found note) of one pitch that start within 0.1 seconds."""
    when, at, pairs, used = fit(np.array([n.start for n in ref])), {}, [], set()
    for j, n in enumerate(est):
        at.setdefault(int(n["pitch"]), []).append((n["start"], j))
    for i in np.argsort(when):
        near = [(abs(t - when[i]), j) for t, j in at.get(ref[i].midi, ()) if j not in used and abs(t - when[i]) <= 0.1]
        if near:
            j = min(near)[1]
            used.add(j)
            pairs.append((ref[i], est[j]))
    return pairs


def notes(tab, fit, result):
    """The lead sheet has one guitar, the tab every player. So: how many of its notes someone but the
    singer plays, how many of the main guitar's it has, and whether those are on the same string."""
    main = tabs.main_guitar(tab)
    if main is None or not main.notes or not result["notes"]:
        return {}
    a, z = fit(0.0), fit(tab.duration)
    est = [n for n in result["notes"] if a - 0.1 <= n["start"] <= z]
    played = [n for t in tab.tracks if any(t.tuning) and not re.search(VOICE, t.name, re.I) for n in t.notes]
    if not est:
        return {"notes_f": 0.0}

    own = match(fit, main.notes, est)
    p, r = len(match(fit, played, est)) / len(est), len(own) / len(main.notes)
    out = {"notes_p": p, "notes_r": r, "notes_f": 2 * p * r / (p + r) if p + r else 0.0}
    strings = [n.string == e["string"] for n, e in own if e.get("string") is not None]
    if len(strings) >= 20 and tuple(main.tuning) == tabs.STANDARD and not main.capo:
        out["string"] = float(np.mean(strings))
    if len(strings) >= 20 and len(main.tuning) == 6:
        out["fret"] = float(np.mean([(n.string, n.fret) == (e["string"], e["fret"]) for n, e in own if e.get("string") is not None]))
    return out


def held(tab):
    """The main guitar's shape in each chord the tab names: (start, end, {string: (fret, midi)}). It is the
    fret held longest on every string that sounds a tenth of the time, and takes three strings to be one."""
    main = tabs.main_guitar(tab)
    if main is None or not main.notes:
        return
    played = sorted(main.notes, key=lambda n: n.start)
    starts = np.array([n.start for n in played])
    longest = max(n.end - n.start for n in played)
    for a, b, _ in tab.chords:
        frets = {}
        for n in played[np.searchsorted(starts, a - longest):np.searchsorted(starts, b)]:
            both = min(n.end, b) - max(n.start, a)
            if both > 0.05:
                on = frets.setdefault(n.string, {})
                on[n.fret, n.midi] = on.get((n.fret, n.midi), 0) + both
        shape = {k: max(v, key=v.get) for k, v in frets.items() if sum(v.values()) >= 0.1 * (b - a)}
        if len(shape) >= 3:
            yield a, b, shape


def voicings(tab, fit, result):
    """What the chord diagrams get right, against `held`."""
    main = tabs.main_guitar(tab)
    if main is None or not main.notes or not result["shapes"]:
        return {}
    plain = tuple(main.tuning) == tabs.STANDARD and not main.capo
    total = same = agree = 0.0
    for a, b, shape in held(tab):
        x, y = float(fit(a)), float(fit(b))
        if y <= max(x, 0):
            continue
        total += y - x
        most, got = max(((min(y, e) - max(x, s), frets) for s, e, frets in result["shapes"]), key=lambda o: o[0])
        if most <= 0:
            continue
        got = {k: fret for k, fret in enumerate(got) if fret is not None}
        same += (y - x) * (got == {k: fret for k, (fret, _) in shape.items()})
        ours, theirs = {result["open"][k] + fret for k, fret in got.items()}, {midi for _, midi in shape.values()}
        agree += (y - x) * len(ours & theirs) / len(ours | theirs)
    if total < 20:
        return {}
    return {"voicing_notes": agree / total, **({"voicing": same / total} if plain else {}),
            **({"shape": same / total} if len(main.tuning) == 6 else {})}


def key(song, result):
    if "key" in song.unscored.split():
        return {}
    a, b = (f"{catalog.pitch(k).lower()} {k.split()[1]}" for k in (song.key, result["key"]))
    return {"key": float(a == b), "key_near": float(mir_eval.key.weighted_score(a, b))}


def score(song, tab, fit, tight, result):
    """One song's numbers; what its files don't say for sure is left out."""
    tight = tight >= TIGHT
    return {**chords(tab, fit, result), **key(song, result), **tuning(tab, result), **rhythm(song, tab, fit, result, tight),
            **({**notes(tab, fit, result), **voicings(tab, fit, result)} if tight else {})}
