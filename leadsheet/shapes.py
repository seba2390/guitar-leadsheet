"""Guitar chord voicings: every playable shape, scored against the notes heard.

The library holds every fingering a hand can make in standard tuning (span of
four frets, at most four fingers with a barre, three or more strings sounding,
at most two muted strings inside the shape), each with its exact pitches. A
segment's voicing is the shape whose pitches best explain the pitches Basic
Pitch heard there, at the octave they were heard, among shapes that spell the
segment's chord. Across the song, a Viterbi pass keeps the hand from jumping
around the neck when the evidence does not ask for it.
"""
from functools import lru_cache

import numpy as np

from .chords import MASK, ESS, NQ, QNAMES, QUALITIES

TUNING = np.array([40, 45, 50, 55, 59, 64])  # E2 A2 D3 G3 B3 E4, low E first
MAX_POS = 14
UNISON = 0.9
OPEN_HIGH = 0.9
ERGO = {"fingers": 0.15, "stretch": 0.3, "open_mid": 0.35, "w_dict": 0.5, "w_learn": 0.6}


def finger_count(f):
    """Fingers a shape needs: one barre may cover every note on the lowest fret (if
    no open string rings under it); above it, one finger may flatten adjacent strings
    at the same fret."""
    idx = np.arange(6)
    fretted = np.where(f > 0, f, 99)
    lo = fretted.min(1)
    on_lo = (f == lo[:, None]) & (f > 0)
    up = (f > lo[:, None]) & (f > 0)
    joined = np.zeros(len(f), int)
    for k in range(1, 6):
        joined += up[:, k] & (f[:, k] == f[:, k - 1])
    above = up.sum(1) - joined
    lo_first = np.where(on_lo, idx, 9).min(1)
    lo_last = np.where(on_lo, idx, -1).max(1)
    between = (idx >= lo_first[:, None]) & (idx <= lo_last[:, None])
    barre_ok = ~((f == 0) & between).any(1)
    return above + np.where(barre_ok, np.minimum(on_lo.sum(1), 1), on_lo.sum(1))


@lru_cache(maxsize=1)
def library():
    """(frets (S, 6) int8 with -1 = muted, pitches (S, 6) int16 with -1 = muted)."""
    rows = []
    for p in range(0, MAX_POS + 1):
        choices = sorted({-1, 0} | ({p, p + 1, p + 2, p + 3} if p > 0 else {1, 2, 3, 4}))
        grid = np.array(np.meshgrid(*[choices] * 6, indexing="ij")).reshape(6, -1).T
        rows.append(grid)
    f = np.unique(np.concatenate(rows), axis=0).astype(np.int8)
    sounding = f >= 0
    n_sound = sounding.sum(1)
    f = f[n_sound >= 3]
    sounding = f >= 0
    fretted = np.where(f > 0, f, 99)
    lo = fretted.min(1)
    hi = np.where(f > 0, f, -1).max(1)
    span_ok = (hi < 0) | (hi - np.where(lo == 99, 0, lo) <= 3)
    # interior mutes: muted strings between the first and last sounding string
    idx = np.arange(6)
    first = np.where(sounding, idx, 9).min(1)
    last = np.where(sounding, idx, -1).max(1)
    interior = ((~sounding) & (idx >= first[:, None]) & (idx <= last[:, None])).sum(1)
    fingers = finger_count(f)
    keep = span_ok & (interior <= 2) & (fingers <= 4)
    f = f[keep]
    pitches = np.where(f >= 0, TUNING[None, :] + f, -1).astype(np.int16)
    return f, pitches


@lru_cache(maxsize=1)
def shape_tables():
    """Per shape: pitch-class mask, lowest pitch, ergonomic prior and, for each root,
    the quality it spells (-1: none)."""
    f, pitches = library()
    s = f >= 0
    pcmask = np.zeros(len(f), np.int32)
    for k in range(6):
        pcmask |= np.where(s[:, k], 1 << (pitches[:, k] % 12), 0)
    lowest = np.where(s, pitches, 999).min(1)
    # quality lookup by root-relative pitch-class mask (the fifth may be left out)
    lut = np.full(4096, -1, np.int16)
    order = sorted(range(NQ), key=lambda qi: QUALITIES[QNAMES[qi]][2])  # simplest name wins
    for qi in reversed(order):
        full = sum(1 << k for k in range(12) if MASK[qi, k])
        lut[full] = qi
        if MASK[qi, 7] and not ESS[qi, 7]:
            lut[full & ~(1 << 7)] = qi
    quality = np.zeros((12, len(f)), np.int16)
    for r in range(12):
        rel = ((pcmask >> r) | (pcmask << (12 - r))) & 0xFFF
        quality[r] = lut[rel]
    prior = _ergonomics(f) + idiom_bonus(f)
    # the same pitch on two strings is almost never meant
    srt = np.sort(np.where(s, pitches, -1 - np.arange(6)[None, :]), axis=1)
    unisons = (np.diff(srt, axis=1) == 0).sum(1)
    prior = prior - UNISON * unisons
    return pcmask, lowest, quality, prior


def _encode(rel, kind):
    """Vectorized pattern key: kind (0 open, 1 movable) and six frets (-1..20) -> int64."""
    code = np.full(len(rel), kind, np.int64)
    for k in range(6):
        code = code * 32 + (rel[:, k].astype(np.int64) + 1)
    return code


def idiom_bonus(f):
    from . import idioms
    fretted = np.where(f > 0, f, 99)
    lo = np.where(fretted.min(1) == 99, 0, fretted.min(1)).astype(int)
    has_open = (f == 0).any(1)
    rel = np.where(f > 0, f - lo[:, None], f).astype(int)
    code = np.where(has_open, _encode(f.astype(int), 0), _encode(rel, 1))
    valid = ~(has_open & (lo > 5))

    def codes(keys):
        arr = np.array([k[1] for k in keys], int).reshape(-1, 6)
        kinds = np.array([0 if k[0] == "o" else 1 for k in keys])
        return np.array([_encode(arr[i:i + 1], kinds[i])[0] for i in range(len(arr))], np.int64)

    out = np.zeros(len(f), np.float32)
    d = list(idioms.dictionary())
    if d:
        out += ERGO["w_dict"] * (np.isin(code, codes(d)) & valid)
    L = idioms.learned()
    if L:
        keys = list(L)
        lc = codes(keys)
        vals = np.log1p(np.array([L[k] for k in keys], float)) / np.log1p(max(L.values()))
        order = np.argsort(lc)
        lc, vals = lc[order], vals[order]
        pos = np.clip(np.searchsorted(lc, code), 0, len(lc) - 1)
        hit = (lc[pos] == code) & valid
        out += ERGO["w_learn"] * np.where(hit, vals[pos], 0).astype(np.float32)
    return out


def _ergonomics(f):
    s = f >= 0
    idx = np.arange(6)
    first = np.where(s, idx, 9).min(1)
    last = np.where(s, idx, -1).max(1)
    interior = ((~s) & (idx >= first[:, None]) & (idx <= last[:, None])).sum(1)
    fretted = np.where(f > 0, f, 99)
    lo = np.where(fretted.min(1) == 99, 0, fretted.min(1))
    hi = np.where(f > 0, f, 0).max(1)
    n_open = (f == 0).sum(1)
    n_sound = s.sum(1)
    fingers = finger_count(f)
    # stretches between neighbouring fretted strings
    stretch = np.zeros(len(f))
    for k in range(5):
        a, b = f[:, k].astype(int), f[:, k + 1].astype(int)
        both = (a > 0) & (b > 0)
        stretch += both * np.maximum(np.abs(a - b) - 2, 0)
    prior = (-0.35 * interior
             - ERGO["fingers"] * np.maximum(fingers - 3, 0)
             - ERGO["stretch"] * stretch
             - ERGO["open_mid"] * n_open * ((lo >= 3) & (lo < 5))
             - 0.025 * lo
             - 0.12 * np.maximum(hi - lo - 2, 0)
             + 0.04 * n_sound
             # open strings belong to first-position shapes
             - OPEN_HIGH * n_open * (lo >= 5)
             )
    return prior.astype(np.float32)


def evidence_vector(sal88, deharm=0.0):
    """Basic Pitch salience (88 pitches from A0) -> per-MIDI-pitch evidence in [0, 1].

    `deharm` removes that share of what the octave, twelfth and double octave of
    a stronger lower note would put on a pitch (overtones Basic Pitch lets through)."""
    e = np.zeros(128, np.float32)
    v = np.clip(sal88, 0, None).astype(np.float32)
    m = v.max()
    if m <= 0:
        return e
    e[21:109] = v / m
    if deharm > 0:
        out = e.copy()
        for p in range(40, 109):
            h = max(e[p - 12] * 0.8, e[p - 19] * 0.6, e[p - 24] * 0.45)
            out[p] = max(0.0, e[p] - deharm * h)
        e = out / out.max() if out.max() > 0 else out
    return e


LOW, HIGH = 40, 88  # the pitches a library shape can play


@lru_cache(maxsize=1)
def _plays():
    """Per shape, which pitches it plays: bool (S, HIGH - LOW), and how many."""
    f, pitches = library()
    has = np.zeros((len(f), HIGH - LOW), bool)
    rows = np.repeat(np.arange(len(f)), 6)
    cols = pitches.ravel().astype(np.int64)
    m = cols >= 0
    has[rows[m], cols[m] - LOW] = True
    return has, has.sum(1)


def candidates(evidence, root, quality=None, allowed_q=None, top=25, bass_pitch=None,
               tau=0.35, miss=0.9, q_bonus=None, free=None, heard=None, heard_bonus=0.0,
               fret_ll=None, w_fret=0.0, match=None, match_bonus=0.0):
    """The best `top` shapes for a segment: indices and scores.

    Each sounding note scores (evidence - tau); every strong pitch heard that the
    shape leaves out costs `miss` times its evidence. Only shapes whose pitch
    classes spell a chord on `root` are considered, unless `free` is given: then
    any shape may win, those that don't spell one (rootless and partial voicings)
    at a cost of `free`."""
    f, pitches = library()
    pcmask, lowest, qual, prior = shape_tables()
    has, n_pitches = _plays()
    q = qual[root]
    ok = q >= 0
    if allowed_q is not None:
        ok &= allowed_q[np.clip(q, 0, NQ - 1)]
    # score only the shapes that can win
    sub = np.flatnonzero(ok) if free is None else np.arange(len(f))
    if len(sub) == 0:
        return np.array([], int), np.array([])
    pt = pitches[sub]
    sounding = pt >= 0
    ev = np.where(sounding, evidence[np.clip(pt, 0, 127)], 0)
    score = np.where(sounding, ev - tau, 0).sum(1)
    # strong pitches the shape doesn't play (guitar range only)
    strong = np.nonzero(evidence[40:89] > 0.35)[0] + 40
    if len(strong):
        inside = strong[strong < HIGH]
        played = has[sub][:, inside - LOW] @ evidence[inside].astype(np.float64)
        score = score - miss * (evidence[strong].sum() - played)
    score = score + prior[sub]
    if bass_pitch is not None:
        lo = lowest[sub]
        score -= 0.5 * (lo != bass_pitch) + 0.06 * np.abs(lo - bass_pitch).clip(0, 12)
    if q_bonus is not None:
        score += q_bonus[np.clip(q[sub], 0, NQ - 1)]
    if fret_ll is not None and w_fret:
        score = score + w_fret * fret_ll[sub]
    if match is not None and match_bonus:
        # the shape FretNet reads off the strings, exactly
        want = np.array([-1 if x is None else x for x in match], np.int8)
        score = score + match_bonus * (f[sub] == want[None, :]).all(1)
    if heard and heard_bonus:
        # shapes that play exactly the pitches picked out of the note events
        hp = sorted(set(int(x) for x in heard))
        if all(LOW <= x < HIGH for x in hp):
            n_in = has[sub][:, np.array(hp) - LOW].sum(1)
            exact = (n_in == len(hp)) & (n_pitches[sub] == len(hp))
            score = score + heard_bonus * exact
    if free is not None:
        score = np.where(ok[sub], score, score - free)
    k = min(top, len(sub))
    best = np.argpartition(-score, k - 1)[:k]
    best = best[np.argsort(-score[best], kind="stable")]
    return sub[best], score[best]


def fret_loglik(p, played=0.2, floor=1e-3):
    """How well each library shape fits FretNet's hearing of a chord: `p` is
    fretnet.shape_probs() (6 strings x [silent, fret 0, fret 1, ...]). A string
    counts as sounding in proportion to its non-silent probability (reaching
    certainty at `played`); then the fret is scored by its share. Returns one
    log-likelihood per library shape."""
    f, _ = library()
    n_cls = p.shape[1]
    table = np.zeros((6, 21))  # index fret + 1; 0 = muted
    for st in range(6):
        sound = min(1.0, (1.0 - float(p[st, 0])) / played)
        frets = p[st, 1:] / max(float(p[st, 1:].sum()), 1e-9)
        table[st, 0] = np.log(max(1.0 - sound, floor))
        for k in range(min(20, n_cls - 1)):
            table[st, k + 1] = np.log(max(sound * float(frets[k]), floor))
        table[st, n_cls:] = np.log(floor)
    idx = np.clip(f + 1, 0, 20)
    return table[np.arange(6)[None, :], idx].sum(1)


def heard_pitches(notes, start, end, max_notes=5, min_share=0.07):
    """The distinct pitches that carry a chord in [start, end): the salient note
    events (overlap x loudness), plus the lowest one."""
    by_pitch = {}
    for n in notes:
        ov = min(n["end"], end) - max(n["start"], start)
        if ov > 0.02:
            by_pitch[n["pitch"]] = by_pitch.get(n["pitch"], 0.0) + ov * n["amp"]
    total = sum(by_pitch.values())
    if not total:
        return []
    ranked = sorted(by_pitch, key=lambda p: -by_pitch[p])
    keep = [p for p in ranked if by_pitch[p] / total >= min_share][:max_notes]
    lowest = min(by_pitch)
    if by_pitch[lowest] / total >= min_share / 2 and lowest not in keep:
        keep.append(lowest)
    return sorted(set(keep))


def position(shape_idx):
    f, _ = library()
    row = f[shape_idx]
    fr = row[row > 0]
    return float(fr.mean()) if len(fr) else 0.0


def smooth(cands, move=0.06):
    """Viterbi over segments: candidates [(idx, scores)] -> one shape index per segment."""
    if not cands:
        return []
    pos = [np.array([position(i) for i in idx]) for idx, _ in cands]
    delta = cands[0][1].astype(float)
    backs = []
    for k in range(1, len(cands)):
        trans = delta[None, :] - move * np.abs(pos[k][:, None] - pos[k - 1][None, :])
        b = trans.argmax(1)
        backs.append(b)
        delta = trans[np.arange(len(b)), b] + cands[k][1]
    path = [int(np.argmax(delta))]
    for b in reversed(backs):
        path.append(int(b[path[-1]]))
    path.reverse()
    return [int(cands[k][0][j]) for k, j in enumerate(path)]


def shape_of(idx):
    f, _ = library()
    return [None if x < 0 else int(x) for x in f[idx]]


def quality_of(idx, root):
    _, _, qual, _ = shape_tables()
    q = int(qual[root, idx])
    return QNAMES[q] if q >= 0 else None


def pitches_of(idx):
    _, pitches = library()
    return [int(p) for p in pitches[idx] if p >= 0]
