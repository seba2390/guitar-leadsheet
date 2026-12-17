"""Chord naming from transcribed notes.

madmom gives reliable *roots* (major/minor only). Basic Pitch gives the actual
notes, so for each chord segment we weigh the pitch classes that sound and pick
the richest chord quality that explains them (7ths, 9ths, 6ths, dim, ...).
"""
import numpy as np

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


def parse_madmom(label: str):
    """'G:min' -> (7, 'm'); 'N' -> (None, None)."""
    if label == "N" or ":" not in label:
        return None, None
    root, q = label.split(":")
    return NAME_TO_PC[root], ("m" if q == "min" else "")


def segment_notes(notes, start, end):
    """Notes sounding in [start, end) with their overlap-weighted salience."""
    out = []
    for n in notes:
        ov = min(n["end"], end) - max(n["start"], start)
        if ov > 0.02:
            out.append({**n, "w": ov * n["amp"]})
    return out


def pc_profile(seg_notes) -> np.ndarray:
    w = np.zeros(12)
    for n in seg_notes:
        w[n["pitch"] % 12] += n["w"]
    s = w.sum()
    return w / s if s > 0 else w


def bass_pc(seg_notes, below=55):
    low = [n for n in seg_notes if n["pitch"] < below] or seg_notes
    if not low:
        return None
    by_pitch = {}
    for n in low:
        by_pitch[n["pitch"]] = by_pitch.get(n["pitch"], 0) + n["w"]
    # strongest of the low notes, ties go to the lowest
    best = max(by_pitch.items(), key=lambda kv: (kv[1], -kv[0]))
    return best[0] % 12


def name_chord(profile: np.ndarray, bass, prior_root, prior_q):
    best = None
    for root in range(12):
        for q, ivs in QUALITIES.items():
            tones = {(root + i) % 12 for i in ivs}
            covered = sum(profile[t] for t in tones)
            missing = sum(1 for i in ivs if i not in OPTIONAL and profile[(root + i) % 12] < 0.04)
            score = 2 * covered - 1 - 0.18 * missing - 0.05 * len(ivs)
            if prior_root is not None and root == prior_root:
                score += 0.20
                if prior_q == ("m" if 3 in ivs and 4 not in ivs else ""):
                    score += 0.05
            if bass is not None and root == bass:
                score += 0.06
            if best is None or score > best[0]:
                best = (score, root, q)
    _, root, q = best
    return root, q


def label(root, q, bass, flats):
    """Chord symbol; a slash bass is shown only when it is not a chord tone."""
    s = pc_name(root, flats) + q
    tones = {(root + i) % 12 for i in QUALITIES[q]}
    if bass is not None and bass not in tones:
        s += "/" + pc_name(bass, flats)
    return s


def voicing_profile(pitches, seg_notes) -> np.ndarray:
    """Pitch-class weights restricted to the notes actually in the chosen shape."""
    keep = set(pitches)
    return pc_profile([n for n in seg_notes if n["pitch"] in keep])


MODES = {0: "Ionian (major)", 2: "Dorian", 4: "Phrygian", 5: "Lydian",
         7: "Mixolydian", 9: "Aeolian (natural minor)", 11: "Locrian"}
LY_MODES = {0: "major", 2: "dorian", 4: "phrygian", 5: "lydian", 7: "mixolydian", 9: "minor", 11: "locrian"}


def tonality(segments, key_label: str) -> dict:
    """Combine madmom's key (= the scale / key signature) with the chord that
    the music actually rests on (= the tonal centre) to get tonic + mode.

    e.g. madmom says 'F major' but most time is spent on Gm -> G Dorian.
    """
    tonic_name, mode = key_label.split()
    k = NAME_TO_PC[tonic_name]
    scale_major = (k + 3) % 12 if mode == "minor" else k
    scale = {(scale_major + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)}
    weight = np.zeros(12)
    for s in segments:
        weight[s["root"]] += s["beats"] * (1.5 if s is segments[-1] else 1.0)
    for pc in range(12):
        if pc not in scale:
            weight[pc] = 0
    tonic = int(np.argmax(weight))
    degree = (tonic - scale_major) % 12
    flats = scale_major in {5, 10, 3, 8, 1, 6}
    return {"tonic": tonic, "tonic_name": pc_name(tonic, flats), "mode": MODES[degree],
            "ly_mode": LY_MODES[degree], "scale_major": scale_major, "flats": flats,
            "madmom_key": key_label}
