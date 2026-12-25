"""Guitar chord voicings: every playable shape, scored against the notes heard.

The library holds every fingering a hand can make (span of
four frets, at most four fingers with a barre, three or more strings sounding,
at most two muted strings inside the shape), each with its exact pitches. A
segment's voicing is the shape whose pitches best explain the pitches Basic
Pitch heard there, at the octave they were heard, among shapes that spell the
segment's chord. Across the song, a Viterbi pass keeps the hand from jumping
around the neck when the evidence does not ask for it.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..harmony.chords import MASK, ESS, NQ, QNAMES, QUALITIES
from .tuning import STANDARD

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
def fingerings():
    """Frets (S, 6), int8 with -1 = muted."""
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
    return f[keep]


@lru_cache(maxsize=4)
def library(strings=STANDARD):
    """(`fingerings`, their pitches (S, 6) int16 with -1 = muted). `strings`: what the open ones sound."""
    f = fingerings()
    return f, np.where(f >= 0, np.array(strings)[None, :] + f, -1).astype(np.int16)


@lru_cache(maxsize=4)
def shape_tables(strings=STANDARD):
    """Per shape: pitch-class mask, lowest pitch, ergonomic prior and, for each root,
    the quality it spells (-1: none)."""
    f, pitches = library(strings)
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
    """Note salience (88 pitches from A0) -> per-MIDI-pitch evidence in [0, 1].

    `deharm` removes that share of what the octave, twelfth and double octave of
    a stronger lower note would put on a pitch (overtones taken for notes)."""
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


@lru_cache(maxsize=1)
def _halves():
    """The library as pairs of half shapes: (every half on the low three strings, on the high three,
    and which of each a shape has). There are a few thousand halves, so what adds up over the strings
    is added up for those, and a shape is one lookup in each."""
    f, out = fingerings(), []
    for k in (0, 3):
        code = ((f[:, k] + 1).astype(np.int32) * 32 + f[:, k + 1] + 1) * 32 + f[:, k + 2] + 1
        kinds, which = np.unique(code, return_inverse=True)
        out.append((np.stack([kinds >> 10, kinds >> 5 & 31, kinds & 31]), which.ravel().astype(np.int32)))
    (low, i), (high, j) = out
    return low, high, i, j


@lru_cache(maxsize=48)
def _spelling(root, allowed, strings):
    """The shapes that spell a chord on `root` of an allowed quality (bytes of a bool array, or None),
    and what `candidates` needs to know of each."""
    _, pitches = library(strings)
    _, lowest, quality, prior = shape_tables(strings)
    q = quality[root]
    ok = q >= 0
    if allowed is not None:
        ok &= np.frombuffer(allowed, bool)[np.clip(q, 0, NQ - 1)]
    sub = np.flatnonzero(ok)
    _, _, i, j = _halves()
    srt = np.sort(pitches[sub], axis=1).astype(np.int64)
    again = np.where((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0), srt[:, 1:], 0)  # a pitch's second string
    twice = np.flatnonzero(again.any(1))
    key = np.zeros(len(sub), np.int64)  # the set of pitches it plays, as bits
    for k in range(6):
        key |= np.where(srt[:, k] >= 0, 1 << np.maximum(srt[:, k] - min(strings), 0), 0)
    return SimpleNamespace(sub=sub, i=i[sub], j=j[sub], prior=prior[sub].astype(float), lowest=lowest[sub],
                           quality=q[sub], twice=twice, again=again[twice], key=key)


def candidates(evidence, root, allowed_q=None, top=25, bass_pitch=None, tau=0.35, miss=0.9, q_bonus=None,
               heard=None, heard_bonus=0.0, fret_ll=None, w_fret=0.0, strings=STANDARD):
    """The best `top` shapes for a segment that spell a chord on `root`: indices and scores.

    Each sounding note scores (evidence - tau); every strong pitch heard that the
    shape leaves out costs `miss` times its evidence."""
    c = _spelling(int(root), None if allowed_q is None else np.asarray(allowed_q, bool).tobytes(), strings)
    if len(c.sub) == 0:
        return np.array([], int), np.array([])
    evidence = np.asarray(evidence, float)
    strong = np.where(evidence > 0.35, evidence, 0.0)  # in the guitar's range only
    strong[:min(strings)] = strong[89:] = 0
    table = np.zeros((6, 21))  # what each string adds, by fret + 1; 0 = muted
    at = np.array(strings)[:, None] + np.arange(20)
    table[:, 1:] = evidence[at] - tau + miss * strong[at]
    if fret_ll is not None and w_fret:
        table += w_fret * fret_ll
    low, high, _, _ = _halves()
    score = (table[0][low[0]] + table[1][low[1]] + table[2][low[2]])[c.i]
    score += (table[3][high[0]] + table[4][high[1]] + table[5][high[2]])[c.j]
    score[c.twice] -= miss * strong[c.again].sum(1)  # on two strings it is still one pitch heard
    score += c.prior - miss * strong.sum()
    if bass_pitch is not None:
        away = np.abs(np.arange(1000) - bass_pitch)
        score -= (0.5 * (away > 0) + 0.06 * np.minimum(away, 12))[c.lowest]
    if q_bonus is not None:
        score += q_bonus[c.quality]
    if heard and heard_bonus and min(heard) >= min(strings):
        # shapes that play exactly the pitches picked out of the note events
        score[c.key == sum(1 << int(p - min(strings)) for p in set(heard))] += heard_bonus
    k = min(top, len(score))
    best = np.argpartition(-score, k - 1)[:k]
    best = best[np.argsort(-score[best], kind="stable")]
    return c.sub[best], score[best]


def fret_loglik(p, played=0.2, floor=1e-3):
    """How well each fret of each string fits FretNet's hearing of a chord: `p` is
    fretnet.shape_probs() (6 strings x [silent, fret 0, fret 1, ...]). A string
    counts as sounding in proportion to its non-silent probability (reaching
    certainty at `played`); then the fret is scored by its share. Returns
    log-likelihoods, 6 strings x [muted, fret 0, ...]; a shape's is their sum."""
    n = min(20, p.shape[1] - 1)
    frets = p[:, 1:].astype(float)
    sound = np.minimum(1.0, (1.0 - p[:, 0].astype(float)) / played)
    table = np.full((6, 21), np.log(floor))
    table[:, 0] = np.log(np.maximum(1.0 - sound, floor))
    share = frets / np.maximum(frets.sum(1, keepdims=True), 1e-9)
    table[:, 1:n + 1] = np.log(np.maximum(sound[:, None] * share[:, :n], floor))
    return table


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
    row = fingerings()[shape_idx]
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
    return [None if x < 0 else int(x) for x in fingerings()[idx]]


def quality_of(idx, root, strings=STANDARD):
    _, _, qual, _ = shape_tables(strings)
    q = int(qual[root, idx])
    return QNAMES[q] if q >= 0 else None


def pitches_of(idx, strings=STANDARD):
    _, pitches = library(strings)
    return [int(p) for p in pitches[idx] if p >= 0]
