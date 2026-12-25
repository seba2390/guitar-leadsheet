"""Chord recognition: beat-synchronous evidence, decoded jointly over the song.

Four independent views of the harmony are measured on every beat:

* madmom's CNN chord model, read through its CRF's observation layer: a
  well-trained major/minor/no-chord posterior, good at roots, blind to 7ths;
* lv-chordia, trained on a large vocabulary: the triad (sus, dim and aug too) and
  the seventh;
* the guitar network's notes folded to pitch classes: the actual notes,
  so 7ths, 6ths, sus and extensions are visible; and its lowest notes: the bass;
* madmom's deep chroma: a second, learned pitch-class view, robust to noise.

Every (root, quality) pair is scored on every beat; a Viterbi pass then picks
the chord sequence, with a cost for changing chord that depends on where in
the bar the change would fall (changes on beat 1 are cheap, off-beats dear).
"""
import numpy as np

# quality -> (intervals, essential intervals, log prior). The fifth is optional
# unless it defines the chord (dim, aug, power chord).
QUALITIES = {
    "": ((0, 4, 7), (0, 4), 0.0),
    "m": ((0, 3, 7), (0, 3), 0.0),
    "7": ((0, 4, 7, 10), (0, 4, 10), -0.10),
    "maj7": ((0, 4, 7, 11), (0, 4, 11), -0.12),
    "m7": ((0, 3, 7, 10), (0, 3, 10), -0.10),
    "m7(b5)": ((0, 3, 6, 10), (0, 3, 6, 10), -0.25),
    "dim7": ((0, 3, 6, 9), (0, 3, 6, 9), -0.35),
    "dim": ((0, 3, 6), (0, 3, 6), -0.45),
    "aug": ((0, 4, 8), (0, 4, 8), -0.50),
    "sus4": ((0, 5, 7), (0, 5, 7), -0.25),
    "sus2": ((0, 2, 7), (0, 2, 7), -0.30),
    "7sus4": ((0, 5, 7, 10), (0, 5, 10), -0.30),
    "5": ((0, 7), (0, 7), -0.20),
    "6": ((0, 4, 7, 9), (0, 4, 9), -0.25),
    "m6": ((0, 3, 7, 9), (0, 3, 9), -0.30),
    "add9": ((0, 2, 4, 7), (0, 2, 4), -0.30),
    "m(add9)": ((0, 2, 3, 7), (0, 2, 3), -0.35),
    "9": ((0, 2, 4, 7, 10), (0, 2, 4, 10), -0.30),
    "maj9": ((0, 2, 4, 7, 11), (0, 2, 4, 11), -0.35),
    "m9": ((0, 2, 3, 7, 10), (0, 2, 3, 10), -0.35),
    "6/9": ((0, 2, 4, 7, 9), (0, 2, 4, 9), -0.40),
    "13": ((0, 4, 7, 9, 10), (0, 4, 9, 10), -0.45),
    "7(#9)": ((0, 3, 4, 7, 10), (0, 3, 4, 10), -0.45),
    "7(b9)": ((0, 1, 4, 7, 10), (0, 1, 4, 10), -0.50),
    "m(maj7)": ((0, 3, 7, 11), (0, 3, 11), -0.55),
    "m11": ((0, 3, 5, 7, 10), (0, 3, 5, 10), -0.50),
    "7(#5)": ((0, 4, 8, 10), (0, 4, 8, 10), -0.55),
    "maj7(#11)": ((0, 4, 6, 7, 11), (0, 4, 6, 11), -0.60),
    "7sus2": ((0, 2, 7, 10), (0, 2, 10), -0.55),
    "maj7sus2": ((0, 2, 7, 11), (0, 2, 11), -0.60),
    "9sus4": ((0, 2, 5, 7, 10), (0, 2, 5, 10), -0.55),
    "7(b5)": ((0, 4, 6, 10), (0, 4, 6, 10), -0.65),
    "add(#11)": ((0, 4, 6, 7), (0, 4, 6), -0.70),
    "7(11)": ((0, 4, 5, 7, 10), (0, 4, 5, 10), -0.65),
    "6sus2": ((0, 2, 7, 9), (0, 2, 9), -0.70),
    "m7(b9)": ((0, 1, 3, 7, 10), (0, 1, 3, 10), -0.75),
    "13sus4": ((0, 5, 7, 9, 10), (0, 5, 9, 10), -0.75),
    "maj13": ((0, 4, 7, 9, 11), (0, 4, 9, 11), -0.70),
    "m13": ((0, 3, 7, 9, 10), (0, 3, 9, 10), -0.70),
    "7(#9,b13)": ((0, 3, 4, 8, 10), (0, 3, 4, 8, 10), -0.80),
    "7(b9,b13)": ((0, 1, 4, 8, 10), (0, 1, 4, 8, 10), -0.80),
    "7(#11)": ((0, 4, 6, 7, 10), (0, 4, 6, 7, 10), -0.75),
    "9(#11)": ((0, 2, 4, 6, 10), (0, 2, 4, 6, 10), -0.80),
}
QNAMES = list(QUALITIES)
NQ = len(QNAMES)
# madmom's major/minor class for each quality (None: no third, use the better of the two)
THIRD = {q: (4 in iv and "maj") or (3 in iv and "min") or None for q, (iv, _, _) in QUALITIES.items()}
THIRD["7(#9)"] = "maj"
# names a songbook uses less than the notes suggest: it writes C where the singer adds a 6 or a 9
FANCY = np.array([q not in ("", "m", "7", "maj7", "m7", "sus4", "sus2", "5", "dim", "7sus4") for q in QUALITIES], float)
SEVENTH = {q: 10 in iv and "7" or 11 in iv and "maj7" or "" for q, (iv, _, _) in QUALITIES.items()}

# pitch-class masks: MASK[q, k] = 1 if interval k is in quality q
MASK = np.zeros((NQ, 12))
ESS = np.zeros((NQ, 12))
PRIOR = np.zeros(NQ)
for qi, q in enumerate(QNAMES):
    iv, ess, pr = QUALITIES[q]
    MASK[qi, list(iv)] = 1
    ESS[qi, list(ess)] = 1
    PRIOR[qi] = pr

# chord families the beat-level decoder works with; the exact quality is chosen
# per segment, from all of its notes
FAMILY = {}
for _q, (_iv, _, _) in QUALITIES.items():
    if _q in ("5",):
        FAMILY[_q] = "5"
    elif "sus" in _q:
        FAMILY[_q] = "sus"
    elif _q in ("dim", "dim7", "m7(b5)", "m7(b9)") and _q != "m7(b9)":
        FAMILY[_q] = "dim"
    elif _q in ("aug", "7(#5)"):
        FAMILY[_q] = "aug"
    elif 3 in _iv and 4 not in _iv:
        FAMILY[_q] = "min"
    else:
        FAMILY[_q] = "maj"
FAMILIES = ["maj", "min", "dim", "aug", "sus", "5"]
PLAIN = {"maj": "", "min": "m", "dim": "dim", "aug": "aug", "sus": "sus4", "5": "5"}  # each family's simplest quality
FAM_OF = np.array([FAMILIES.index(FAMILY[q]) for q in QNAMES])

DEFAULT_PARAMS = {
    "w_crf": 0.55,       # madmom major/minor/root evidence
    "w_notes": 2.2,      # the guitar's notes: pitch-class template fit
    "w_chroma": 0.4,     # deep chroma template fit
    "w_bass": 0.9,       # bass note = root
    "outside": 1.2,      # penalty weight for salience outside the chord
    "missing": 0.35,     # penalty per essential tone that is not heard
    "w_prior": 1.0,      # quality complexity prior
    "change_down": 0.6,  # cost of a chord change on beat 1
    "change_mid": 1.6,   # ... on the middle beat of the bar
    "change_off": 3.2,   # ... on any other beat
    "w_lv": 0.7,         # lv-chordia's triad
    "w_lv7": 0.3,        # ... and its seventh
    "n_bias": -2.0,      # no-chord score offset
    "detail": "full",    # "triads", "sevenths" or "full"
}

DETAIL = {
    "triads": {"", "m", "5", "dim", "aug", "sus4", "sus2"},
    "sevenths": {"", "m", "5", "dim", "aug", "sus4", "sus2", "7", "maj7", "m7", "m7(b5)", "dim7",
                 "7sus4", "6", "m6", "m(maj7)", "add9", "m(add9)"},
}


def _mean_over(times, values, t0, t1):
    i0, i1 = np.searchsorted(times, [t0, t1])
    if i1 <= i0:
        i = min(max(i0 - 1, 0), len(values) - 1)
        return values[i]
    return values[i0:i1].mean(axis=0)


def beat_intervals(beats, duration=None):
    beats = np.asarray(beats, float)
    ibi = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
    ends = np.append(beats[1:], beats[-1] + ibi)
    if duration is not None:
        ends[-1] = min(ends[-1], max(duration, beats[-1] + 0.05))
    return np.stack([beats, ends], axis=1)


def pitch_salience(bp, t0, t1):
    """Mean note probability per MIDI pitch (index 0 = MIDI 21) over [t0, t1)."""
    return _mean_over(bp["times"], bp["note"], t0, t1)


def fold(sal88, sharpen=1.5):
    """88-pitch salience -> (pitch classes C=0.., bass pitch classes), each summing to 1."""
    s = np.clip(sal88, 0, None) ** sharpen
    pc = np.bincount((np.arange(88) + 21) % 12, s, 12)
    tot = pc.sum()
    pc = pc / tot if tot > 1e-6 else pc
    # bass: the lowest pitches that sound clearly, weighted toward the bottom
    bass = np.zeros(12)
    strong = np.nonzero(s > 0.12 * (s.max() if s.max() > 0 else 1))[0]
    if len(strong):
        lo = strong[0]
        for k in strong[strong <= lo + 7]:
            bass[(k + 21) % 12] += s[k] * (1.0 if k == lo else 0.35)
    tb = bass.sum()
    bass = bass / tb if tb > 1e-6 else bass
    return pc, bass, float(tot)


def template_scores(pc, params):
    """Score every (root, quality) against a pitch-class distribution: (12, NQ)."""
    rot = pc[(np.arange(12)[:, None] + np.arange(12)) % 12]  # rot[r, k] = salience of root r + k
    return rot @ MASK.T - params["outside"] * (rot @ (1 - MASK).T) - params["missing"] * ((rot < 0.035) @ ESS.T)


def _lv_classes():
    """For each quality, lv-chordia's triad type and seventh: (maj, min, sus4, sus2,
    dim, aug) and (none, 7, b7, bb7)."""
    triad, seventh = [], []
    for q in QNAMES:
        iv = set(QUALITIES[q][0])
        third = 0 if 4 in iv else 1 if 3 in iv else 2 if 5 in iv else 3 if 2 in iv else 0
        if third == 1 and 6 in iv and 7 not in iv:
            third = 4
        if third == 0 and 8 in iv and 7 not in iv and 3 not in iv and 1 not in iv:
            third = 5
        triad.append(third)
        seventh.append(1 if 11 in iv else 2 if 10 in iv else 3 if q == "dim7" else 0)
    return np.array(triad), np.array(seventh)


LV_TRIAD, LV_SEVENTH = _lv_classes()


def lv_scores(lv, t0, t1):
    """lv-chordia's log-probabilities over a beat for every (root, quality): of
    the triad, and of the seventh. -> two (12, NQ) arrays and no-chord's."""
    t = np.arange(len(lv["triad"])) / lv["fps"]
    tri = np.log(_mean_over(t, lv["triad"], t0, t1) + 1e-3)
    sev = np.log(_mean_over(t, lv["seventh"], t0, t1) + 1e-2)
    by_type = tri[1:].reshape(6, 12)  # type x root
    return by_type[LV_TRIAD].T, np.tile(sev[LV_SEVENTH], (12, 1)), float(tri[0])


THIRD_AT = np.array([{"maj": 0, "min": 1}.get(THIRD[q], 2) for q in QNAMES])


def beat_evidence(intervals, crf_logp, chroma, bp, params, lv):
    """Per beat: score[i, r, q] and a no-chord score, plus per-beat folded features."""
    n = len(intervals)
    crf_t = (np.arange(len(crf_logp)) + 0.5) / 10.0
    ch_t = (np.arange(len(chroma)) + 0.5) / 10.0
    scores = np.zeros((n, 12, NQ))
    nscore = np.zeros(n)
    feats = []
    # madmom classes are A-based: class k (k < 12) = major on pitch class (k + 9) % 12
    for i, (t0, t1) in enumerate(intervals):
        lp = _mean_over(crf_t, crf_logp, t0, t1)
        maj = np.roll(lp[:12], 9)  # index by C-based root
        mnr = np.roll(lp[12:24], 9)
        crf = np.stack([maj, mnr, np.maximum(maj, mnr) - 0.3], 1)[:, THIRD_AT]
        sal = pitch_salience(bp, t0, t1)
        pc, bass, energy = fold(sal)
        cv = np.roll(_mean_over(ch_t, chroma, t0, t1), 9)
        cv = cv / cv.sum() if cv.sum() > 1e-6 else cv
        s = (params["w_crf"] * crf
             + params["w_notes"] * template_scores(pc, params)
             + params["w_chroma"] * template_scores(cv, params)
             + params["w_bass"] * bass[:, None] * 1.0
             + params["w_prior"] * PRIOR[None, :])
        if energy < 1e-3:
            s = params["w_crf"] * crf + params["w_chroma"] * template_scores(cv, params) + PRIOR
        tri, sev, n_lv = lv_scores(lv, t0, t1)
        s = s + params["w_lv"] * tri + params["w_lv7"] * sev
        scores[i] = s
        nscore[i] = params["w_lv"] * n_lv + params["w_crf"] * lp[24] + params["n_bias"] + (2.0 if energy < 0.05 else 0.0)
        feats.append({"pc": pc, "bass": bass, "energy": energy, "sal": sal})
    allowed = _allowed(params.get("detail", "full"))
    scores[:, :, ~allowed] = -1e9
    return scores, nscore, feats


def repeats(looks, reach=8, most=6, least=0.3, sharp=4.0):
    """How much each beat has to learn from every other one, as (n, n) weights: a beat counts when the
    `reach` beats before and after it look like those around this one, as in another verse.
    `looks`: a vector per beat."""
    n = len(looks)
    x = looks - looks.mean(0)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    alike = np.zeros((n + 2 * reach, n + 2 * reach))
    alike[reach:n + reach, reach:n + reach] = x @ x.T
    total = np.zeros((n, n))
    for d in range(2 * reach + 1):
        total += alike[d:d + n, d:d + n]
    total /= 2 * reach + 1
    near = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < 4
    total[near] = -1
    if n > most:
        total[total < -np.partition(-total, most - 1, axis=1)[:, most - 1:most]] = -1
    return np.where(total > least, np.exp(sharp * (total - 1)), 0.0)


def pooled(scores, nscore, weight):
    """`beat_evidence`'s scores, each beat's averaged with those of the beats it repeats, which count `weight`."""
    ok = scores[0, 0] > -1e8
    own = scores[:, :, ok].max(2)
    w = weight * repeats(np.exp(own - own.max(1, keepdims=True)))
    whole = 1 + w.sum(1)
    scores = scores.copy()
    scores[:, :, ok] = (scores[:, :, ok] + np.tensordot(w, scores[:, :, ok], 1)) / whole[:, None, None]
    return scores, (nscore + w @ nscore) / whole


def _allowed(detail):
    if detail in DETAIL:
        return np.array([q in DETAIL[detail] for q in QNAMES])
    return np.ones(NQ, bool)


def family_scores(scores):
    """(n, 12, NQ) -> (n, 12, families): the best quality of each family."""
    n = len(scores)
    out = np.full((n, 12, len(FAMILIES)), -1e9)
    for fi in range(len(FAMILIES)):
        m = FAM_OF == fi
        if m.any():
            out[:, :, fi] = scores[:, :, m].max(axis=2)
    return out


def viterbi(scores, nscore, beat_pos, bpb, params, return_score=False):
    """Best chord path over (root, family). scores: (n, 12, NQ); beat_pos: 1-based
    position in the bar. Returns [(root, best quality of the family on that beat)]."""
    full = scores
    scores = family_scores(scores)
    n = len(scores)
    NF = len(FAMILIES)
    S = 12 * NF + 1
    obs = np.concatenate([scores.reshape(n, -1), nscore[:, None]], axis=1)
    mid = bpb // 2 + 1 if bpb % 2 == 0 else None
    cost = np.full(n, params["change_off"])
    for i, p in enumerate(beat_pos):
        if p == 1:
            cost[i] = params["change_down"]
        elif mid is not None and p == mid:
            cost[i] = params["change_mid"]
    delta = obs[0].copy()
    back = np.zeros((n, S), np.int32)
    for i in range(1, n):
        best = int(np.argmax(delta))
        switch = delta[best] - cost[i]
        stay = delta
        take_switch = switch > stay
        back[i] = np.where(take_switch, best, np.arange(S))
        delta = np.where(take_switch, switch, stay) + obs[i]
    path = np.zeros(n, np.int32)
    path[-1] = int(np.argmax(delta))
    total = float(delta[path[-1]])
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    out = []
    for k in path:
        if k == S - 1:
            out.append((None, None))
        else:
            r, fi = int(k // NF), int(k % NF)
            out.append((r, FAMILIES[fi]))
    return (out, total) if return_score else out


def segments_from_path(path, intervals):
    segs = []
    for i, lab in enumerate(path):
        if segs and segs[-1]["label"] == lab:
            segs[-1]["b1"] = i + 1
        else:
            segs.append({"b0": i, "b1": i + 1, "label": lab})
    for s in segs:
        s["start"] = float(intervals[s["b0"], 0])
        s["end"] = float(intervals[s["b1"] - 1, 1])
        s["root"], s["quality"] = s.pop("label")
    return segs


def refine_quality(root, pc, bass, params, current):
    """Re-pick the quality of a whole segment from its summed note evidence, root fixed."""
    t = template_scores(pc, params)[root] + params["w_prior"] * PRIOR
    t = t + params["w_bass"] * bass[root]
    allowed = _allowed(params.get("detail", "full"))
    t[~allowed] = -1e9
    qi = int(np.argmax(t))
    return QNAMES[qi]
