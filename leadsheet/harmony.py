"""Chord symbols, and the key and mode a song is in."""
import numpy as np

from . import spelling

PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
NAME_TO_PC = {n: i for i, n in enumerate(PC_SHARP)} | {n: i for i, n in enumerate(PC_FLAT)}

# chord quality -> intervals above the root. The fifth (7) is treated as optional.
QUALITIES = {
    "": (0, 4, 7), "m": (0, 3, 7),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m(maj7)": (0, 3, 7, 11),
    "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "9": (0, 4, 7, 10, 2), "maj9": (0, 4, 7, 11, 2), "m9": (0, 3, 7, 10, 2),
    "6/9": (0, 4, 7, 9, 2), "m6/9": (0, 3, 7, 9, 2),
    "7(b9)": (0, 4, 7, 10, 1), "7(#9)": (0, 4, 7, 10, 3), "13": (0, 4, 10, 9),
    "7(b13)": (0, 4, 10, 8), "m11": (0, 3, 7, 10, 5),
    "dim7": (0, 3, 6, 9), "m7(b5)": (0, 3, 6, 10),
    "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10), "aug": (0, 4, 8), "7(#5)": (0, 4, 8, 10),
}
OPTIONAL = {7}


def pc_name(pc: int, flats: bool) -> str:
    return (PC_FLAT if flats else PC_SHARP)[pc % 12]


def intervals(q):
    """The semitones above its root that a chord quality has."""
    from .chords import QUALITIES as Q2
    return Q2[q][0] if q in Q2 else QUALITIES.get(q, (0, 4, 7))


def label(root, q, bass, key):
    """Chord symbol, spelled for the key (`key`: spelling.key_fifths); a slash
    bass is shown only when it is not a chord tone."""
    s = spelling.chord_name(root, q, key) + q
    if bass is not None and (bass - root) % 12 not in intervals(q):
        s += "/" + spelling.chord_name(bass, "", key)
    return s


MODES = {0: "Ionian (major)", 2: "Dorian", 4: "Phrygian", 5: "Lydian",
         7: "Mixolydian", 9: "Aeolian (natural minor)", 11: "Locrian"}
LY_MODES = {0: "major", 2: "dorian", 4: "phrygian", 5: "lydian", 7: "mixolydian", 9: "minor", 11: "locrian"}
# chords of the major scale, by degree
DIATONIC_MAJOR = {0: "", 2: "m", 4: "m", 5: "", 7: "", 9: "m", 11: "dim"}


def _third(q):
    if q in ("", "7", "maj7", "6", "9", "maj9", "6/9", "13", "add9", "7(#9)", "7(b9)", "aug",
             "7(#5)", "maj7(#11)"):
        return "maj"
    if q in ("m", "m7", "m6", "m9", "m11", "m(add9)", "m(maj7)", "m7(b5)", "dim", "dim7"):
        return "min"
    return None


def tonality_v2(segments, key_probs, found=None, w_net=1.0, w_chords=2.5, net_tonic=0.06,
                quality_check=0.6, cadence=0.5, last=0.15, first=0.25) -> dict:
    """Key from madmom's key network and the chords' fit to each major scale,
    then the mode from the chord the music rests on (as in `tonality`). `found`: (tonic, "major" or
    "minor") when the key finder has settled those; then only the mode is still open."""
    dur = np.zeros(12)       # beats per root
    fit = np.zeros(12)       # per major scale: share of chord-time that is diatonic
    total = sum(s["beats"] for s in segments) or 1
    for s in segments:
        dur[s["root"]] += s["beats"]
    for k in range(12):
        good = 0.0
        for s in segments:
            deg = (s["root"] - k) % 12
            if deg in DIATONIC_MAJOR:
                want = DIATONIC_MAJOR[deg]
                th = _third(s["quality"])
                if th is None or (want == "" and th == "maj") or (want == "m" and th == "min") \
                        or (want == "dim" and s["quality"] in ("dim", "m7(b5)")):
                    good += s["beats"]
                else:
                    good += 0.3 * s["beats"]
            # V7 of the relative minor (harmonic minor) is common enough to forgive
            elif deg == 4 and _third(s["quality"]) == "maj":
                good += 0.5 * s["beats"]
        fit[k] = good / total
    p = np.asarray(key_probs, float).ravel()
    net = np.zeros(12)  # per major-scale (relative minor folded in)
    for c in range(24):
        tonic = (c % 12 + 9) % 12
        scale = tonic if c < 12 else (tonic + 3) % 12
        net[scale] += p[c]
    score = w_net * np.log(net + 1e-3) + w_chords * 4 * fit
    scale_major = int(np.argmax(score))
    scale = {(scale_major + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)}
    # tonal centre: where the music rests (time, the final chord, the network's tonic)
    weight = np.zeros(12)
    for s in segments:
        # a chord counts for its root as tonic only with the third the scale gives
        # that degree (F# major in B minor is the dominant, not an F# Phrygian tonic)
        want = DIATONIC_MAJOR.get((s["root"] - scale_major) % 12)
        th = _third(s["quality"])
        clash = th is not None and ((want == "" and th != "maj") or (want == "m" and th != "min"))
        weight[s["root"]] += s["beats"] * (1 - quality_check if clash else 1.0)
    # cadences: a major chord a fifth above resolving down (V-I), or a fourth (IV-I)
    for a, b in zip(segments, segments[1:]):
        if a["root"] == b["root"]:
            continue
        step = (a["root"] - b["root"]) % 12
        if step == 7 and _third(a["quality"]) in ("maj", None):
            weight[b["root"]] += cadence * b["beats"]
        elif step == 5:
            weight[b["root"]] += 0.5 * cadence * b["beats"]
    if segments:
        weight[segments[-1]["root"]] += last * total
        weight[segments[0]["root"]] += first * total
    for c in range(24):
        tonic = (c % 12 + 9) % 12
        weight[tonic] += net_tonic * total * p[c]
    for pc in range(12):
        if pc not in scale:
            weight[pc] = 0
    # only Ionian / Aeolian unless a modal centre is clearly where the music rests
    tonic = int(np.argmax(weight))
    degree = (tonic - scale_major) % 12
    if degree not in (0, 9):
        ion, aeo = weight[scale_major], weight[(scale_major + 9) % 12]
        if weight[tonic] < 1.6 * max(ion, aeo):
            tonic = scale_major if ion >= aeo else (scale_major + 9) % 12
            degree = (tonic - scale_major) % 12
    if found and (tonic, "minor" if degree in (2, 4, 9, 11) else "major") != found:
        tonic, degree = found[0], 0 if found[1] == "major" else 9
        scale_major = (tonic - degree) % 12
    flats = scale_major in {5, 10, 3, 8, 1, 6}
    madmom_label = ["A", "Bb", "B", "C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab"]
    c = int(np.argmax(p))
    return {"tonic": tonic, "tonic_name": pc_name(tonic, flats), "mode": MODES[degree],
            "ly_mode": LY_MODES[degree], "scale_major": scale_major, "flats": flats,
            "madmom_key": f"{madmom_label[c % 12]} {'major' if c < 12 else 'minor'}"}
