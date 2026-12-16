"""Scores for a transcription against ground truth (mir_eval where it applies)."""
from collections import Counter, defaultdict

import mir_eval
import numpy as np

PC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
TUNING = (40, 45, 50, 55, 59, 64)

# Leadsheet chord qualities -> Harte (mir_eval) shorthand.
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
    lab = f"{PC[root % 12]}:{q}"
    if bass is not None and bass % 12 != root % 12:
        iv = (bass - root) % 12
        deg = {0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5",
               8: "b6", 9: "6", 10: "b7", 11: "7"}[iv]
        lab += "/" + deg
    return lab


def chord_scores(ref, est, end=None):
    """ref/est: [(start, end, harte_label)]. Duration-weighted recall per MIREX rule."""
    ref_iv = np.array([[s, e] for s, e, _ in ref])
    ref_lab = [l for *_, l in ref]
    if not est:
        est = [(ref_iv[0, 0], ref_iv[-1, 1], "N")]
    est_iv = np.array([[s, e] for s, e, _ in est])
    est_lab = [l for *_, l in est]
    est_iv, est_lab = mir_eval.util.adjust_intervals(
        est_iv, est_lab, ref_iv.min(), ref_iv.max(), mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)
    iv, r, e = mir_eval.util.merge_labeled_intervals(ref_iv, ref_lab, est_iv, est_lab)
    dur = mir_eval.util.intervals_to_durations(iv)
    out = {}
    for name, fn in [("root", mir_eval.chord.root), ("majmin", mir_eval.chord.majmin),
                     ("thirds", mir_eval.chord.thirds), ("sevenths", mir_eval.chord.sevenths),
                     ("tetrads", mir_eval.chord.tetrads), ("mirex", mir_eval.chord.mirex)]:
        comp = fn(r, e)
        out[name] = float(mir_eval.chord.weighted_accuracy(comp, dur)) if (comp >= 0).any() else float("nan")
    out["seg"] = float(mir_eval.chord.seg(ref_iv, est_iv))
    return out


def beat_scores(ref_beats, ref_downbeats, est_beats, est_downbeats):
    rb, eb = np.asarray(ref_beats, float), np.asarray(est_beats, float)
    rd, ed = np.asarray(ref_downbeats, float), np.asarray(est_downbeats, float)
    return {"beat_f": float(mir_eval.beat.f_measure(rb, eb)) if len(eb) else 0.0,
            "downbeat_f": float(mir_eval.beat.f_measure(rd, ed)) if len(ed) else 0.0}


def tempo_scores(ref, est):
    ok1 = abs(est - ref) <= 0.04 * ref
    ok2 = any(abs(est * f - ref) <= 0.04 * ref for f in (1, 2, 0.5, 3, 1 / 3))
    return {"tempo_acc1": float(ok1), "tempo_acc2": float(ok2)}


def key_scores(ref, est):
    """ref/est like 'Eb major' / 'C minor'."""
    ref = ref.replace(":", " ")
    try:
        w = mir_eval.key.weighted_score(ref, est)
    except Exception:
        w = 0.0
    return {"key_weighted": float(w), "key_exact": float(w == 1.0)}


def gt_shapes(notes, chords, min_share=0.0):
    """For each ground-truth chord segment, the shape actually fretted: per string,
    the fret held longest within the segment (None if the string is silent).

    With min_share, the *held* voicing, as a chord diagram shows it: a string
    counts only if it sounds for at least that share of the segment, so a bass
    note picked once or a string brushed in passing is left out."""
    out = []
    for s, e, lab in chords:
        dur = defaultdict(Counter)
        for n in notes:
            ov = min(n["end"], e) - max(n["start"], s)
            if ov > 0.05:
                dur[n["string"]][n["fret"]] += ov
        need = min_share * (e - s)
        shape = [dur[k].most_common(1)[0][0] if dur[k] and sum(dur[k].values()) >= need else None
                 for k in range(6)]
        out.append((s, e, lab, shape))
    return out


def voicing_scores(gt, est_segments):
    """gt: gt_shapes(); est_segments: [(start, end, shape)]. Each GT segment is compared
    with the estimated shape sounding at most of it (duration-weighted)."""
    tot = exact = pset = pcset = strings = jac = 0.0
    for s, e, lab, shape in gt:
        if sum(f is not None for f in shape) < 2:
            continue
        best, best_ov = None, 0
        for es, ee, eshape in est_segments:
            ov = min(e, ee) - max(s, es)
            if ov > best_ov:
                best, best_ov = eshape, ov
        w = e - s
        tot += w
        if best is None:
            continue
        gp = {TUNING[k] + f for k, f in enumerate(shape) if f is not None}
        ep = {TUNING[k] + f for k, f in enumerate(best) if f is not None}
        exact += w * (list(best) == list(shape))
        pset += w * (gp == ep)
        pcset += w * ({p % 12 for p in gp} == {p % 12 for p in ep})
        jac += w * len(gp & ep) / max(len(gp | ep), 1)
        strings += w * np.mean([a == b for a, b in zip(best, shape)])
    if not tot:
        return {}
    return {"shape_exact": exact / tot, "pitchset": pset / tot, "pcset": pcset / tot,
            "string_acc": strings / tot, "pitch_jaccard": jac / tot}


def note_scores(ref_notes, est_notes):
    """Onset-only note F-measure; for matched notes, the share on the right string."""
    if not est_notes:
        return {"note_f": 0.0, "note_p": 0.0, "note_r": 0.0, "string_acc_matched": float("nan")}
    ri = np.array([[n["start"], max(n["end"], n["start"] + 0.01)] for n in ref_notes])
    rp = mir_eval.util.midi_to_hz(np.array([n["pitch"] for n in ref_notes], float))
    ei = np.array([[n["start"], max(n["end"], n["start"] + 0.01)] for n in est_notes])
    ep = mir_eval.util.midi_to_hz(np.array([n["pitch"] for n in est_notes], float))
    match = mir_eval.transcription.match_notes(ri, rp, ei, ep, offset_ratio=None)
    p = len(match) / len(est_notes)
    r = len(match) / len(ref_notes)
    f = 2 * p * r / (p + r) if p + r else 0.0
    ok = [ref_notes[i]["string"] == est_notes[j].get("string") for i, j in match
          if est_notes[j].get("string") is not None]
    return {"note_f": f, "note_p": p, "note_r": r,
            "string_acc_matched": float(np.mean(ok)) if ok else float("nan")}


def tab_oracle_scores(ref_notes, assign):
    """String assignment given the true pitches: share of notes on the right string."""
    ok = [n["string"] == s for n, s in zip(ref_notes, assign)]
    return {"tab_oracle_string_acc": float(np.mean(ok)) if ok else float("nan")}
