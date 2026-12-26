"""Tablature: put every transcribed note on a string and fret.

Notes that start together form a group (a strum or a pinch). Each group gets a
set of playable placements (one note per string, a stretch of at most four
frets); a Viterbi pass over the groups picks the placements that keep the hand
still, stay low on the neck, use open strings where a guitarist would, and agree
with the chord shape that is being held at that moment.
"""
import numpy as np

from .tuning import STANDARD

MAX_FRET = 19
GROUP_S = 0.035
REACH = 4      # frets between the lowest and the highest finger: tabs of all kinds keep to it
STRAY = 8.0    # what it costs to take a note for another player's, as a string's cost
MOVED = 1.0    # what it costs to play a chord on other strings than the one before, as a string's cost
IN_A_ROW = 4.0  # seconds from one chord to the next, at most, for that
WAYS = 14      # how many ways to play each of those chords are looked at

PARAMS = {"move": 0.22, "height": 0.035, "span": 0.18, "open": 0.05, "shape": 0.8, "top": 40,
          "high_string_low_fret": 0.0,
          # clean-up before placing: notes quieter than this share of the loud ones,
          # shorter than min_dur, or outside the held chord and quieter than off_shape
          "min_amp": 0.0, "min_dur": 0.0, "off_shape": 0.0}


def clean(notes, shape_at, params, strings=STANDARD):
    """Drop what is most likely not played: faint notes, blips, and quiet notes
    that are not in the chord being held (overtones, string noise)."""
    if not notes:
        return notes
    loud = float(np.percentile([n["amp"] for n in notes], 90)) or 1.0
    out = []
    for n in notes:
        rel = n["amp"] / loud
        if rel < params["min_amp"] or n["end"] - n["start"] < params["min_dur"]:
            continue
        if params["off_shape"] > 0 and rel < params["off_shape"]:
            shape = shape_at(n["start"])
            if shape is not None:
                pcs = {(strings[i] + f) % 12 for i, f in enumerate(shape) if f is not None}
                if pcs and n["pitch"] % 12 not in pcs:
                    continue
        out.append(n)
    return out


def groups(notes, window=GROUP_S):
    out = []
    for i, n in enumerate(sorted(range(len(notes)), key=lambda k: notes[k]["start"])):
        nt = notes[n]
        if out and nt["start"] - notes[out[-1][0]]["start"] <= window:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _placements(pitches, shape, params, limit, heard=None, strings=STANDARD):
    """Playable string/fret placements for the pitches (high to low), with local
    costs. `heard`: per pitch, what each string costs by ear."""
    res = []
    pitches = sorted(pitches, reverse=True)

    def rec(i, used, frets, cost):
        if len(res) > 4000:
            return
        if i == len(pitches):
            fretted = [f for f in frets.values() if f > 0]
            span = max(fretted) - min(fretted) if fretted else 0
            if span > REACH:
                return
            c = cost + params["span"] * span
            res.append((c, dict(frets)))
            return
        p = pitches[i]
        for s in range(6):
            if s in used:
                continue
            f = p - strings[s]
            if 0 <= f <= MAX_FRET:
                c = params["height"] * f - (params["open"] if f == 0 else 0)
                if shape is not None and shape[s] == f:
                    c -= params["shape"]
                if heard is not None:
                    c += heard[p][s]
                used.add(s)
                frets[s] = f
                rec(i + 1, used, frets, cost + c)
                used.discard(s)
                del frets[s]

    rec(0, set(), {}, 0.0)
    res.sort(key=lambda r: r[0])
    return res[:limit]


def _centroid(frets, prev):
    fretted = [f for f in frets.values() if f > 0]
    return float(np.mean(fretted)) if fretted else prev


def follow(notes, costs, strings, segments, attacks):
    """Adjust the final string costs using the isolated guitar, diagrams and hand movement."""
    start, pitch, conf = (np.array([n[k] for n in notes]) for k in ("start", "pitch", "conf"))
    frets = pitch[:, None] - strings
    rows = np.flatnonzero(((frets >= 0) & (frets <= MAX_FRET)).any(1))
    if not len(rows):
        return costs
    i = rows[np.lexsort((pitch[rows], start[rows]))]
    t, p, sure = start[i], pitch[i], conf[i]
    fret = frets[i]
    adjusted = np.array(costs, dtype=float, copy=True)
    # A high accompaniment with little low-string activity often has its
    # bass on the A string. Don't impose that assumption on a solo line.
    if len(i) >= 100 and np.mean(np.diff(t) <= GROUP_S) >= .25:
        mass = np.bincount(p, weights=sure * attacks[i]).cumsum()
        bass = np.searchsorted(mass, .1 * mass[-1])
        if mass[-1] >= 10 and strings[2] < bass < strings[-1]:
            weight = min(1., (bass - strings[2]) / REACH)
            adjusted[i] += 4 * weight * np.clip(bass - strings[1] - fret, 0, 6)
    if segments:
        j = np.searchsorted([s["start"] for s in segments], t + .05, side="right") - 1
        active = (j >= 0) & (t < np.array([s["end"] for s in segments])[j])
        ringing = np.array([[f == 0 for f in s["shape"]] for s in segments])
        adjusted[i] -= 4 * (active[:, None] & ringing[j] & (fret == 0))
    adjusted[i] -= _position(t, fret, sure, adjusted[i])
    return adjusted


def _position(t, fret, sure, costs):
    """Score four-fret windows in both directions. A pause makes a jump cheaper."""
    from scipy.special import softmax
    valid = (fret >= 0) & (fret <= MAX_FRET)
    chance = softmax(np.where(valid, -.45 * costs, -np.inf), axis=1)
    low = np.arange(1, MAX_FRET - REACH + 2)
    distance = fret[:, :, None] - low
    # An open string can ring under any position of the fretting hand.
    reached = (fret[:, :, None] == 0) | ((distance >= 0) & (distance < REACH))
    support = (chance[:, :, None] * reached).sum(1)
    evidence = np.log(.1 + support) * sure[:, None]
    jump = np.minimum(abs(low[:, None] - low), 5)

    def path(order):
        states = np.zeros_like(evidence)
        prev = order[0]
        for i in order[1:]:
            cost = jump * (1.8 / (1 + 5 * abs(t[i] - t[prev])))
            states[i] = ((states[prev] + evidence[prev])[:, None] - cost).max(0)
            prev = i
        return states

    index = range(len(t))
    prob = softmax(path(index) + path(index[::-1]) + evidence, axis=1)
    return np.log(.04 + (prob[:, None] * reached).sum(2))


def place(notes, costs, strings=STANDARD):
    """The notes with "string" (0 = low E) and "fret". `costs`: notes x 6, what each string costs a note;
    `strings`: what the open ones sound.
    Notes struck together go where one hand reaches them all, one to a string, in the hand position that
    explains them best. Several players' notes come together here, so a note that hand doesn't reach is
    taken for someone else's and left out (the less sure it is, the sooner), and so are notes above the neck."""
    on_neck = [i for i, n in enumerate(notes) if min(strings) <= n["pitch"] <= max(strings) + MAX_FRET]
    if not on_neck:
        return []
    notes, frets = [notes[i] for i in on_neck], np.array([notes[i]["pitch"] for i in on_neck])[:, None] - strings
    costs = np.where((frets >= 0) & (frets <= MAX_FRET), np.asarray(costs, float)[on_neck], np.inf)
    sure = np.array([n.get("conf", 1.0) for n in notes])[:, None]
    worth = (STRAY - (costs - costs.min(1, keepdims=True))) * sure  # of having a note on a string, against leaving it out
    strokes = []  # the notes of each, from its lowest, and their strings
    for stroke in groups(notes):
        placed = sorted(_in_one_hand(worth[stroke], frets[stroke]), key=lambda x: (notes[stroke[x[0]]]["pitch"], x[1]))
        if placed:
            strokes.append(([stroke[i] for i, _ in placed], tuple(int(s) for _, s in placed)))
    costs = np.where(np.isfinite(costs), costs, 1e3) * sure
    starts, pitches = [n["start"] for n in notes], [n["pitch"] for n in notes]
    strokes = _on_the_same_strings(_in_one_place(strokes, costs, pitches), costs, pitches, starts, strings)
    out = [{**notes[i], "string": s, "fret": int(frets[i, s])} for stroke, on in strokes for i, s in zip(stroke, on)]
    return sorted(out, key=lambda n: (n["start"], n["string"]))


def _in_one_place(strokes, costs, pitches):
    """A chord of three notes or more that comes back in the song is played in the same place every time (in tabs, 99% of
    the time): of the places it was given, the one that costs least over all its returns."""
    returns = {}
    for k, (stroke, _) in enumerate(strokes):
        if len(stroke) >= 3:
            returns.setdefault(tuple(pitches[i] for i in stroke), []).append(k)
    out = list(strokes)
    for again in returns.values():
        total = sum(costs[strokes[k][0]] for k in again)
        best = min({strokes[k][1] for k in again}, key=lambda on: (total[np.arange(len(on)), list(on)].sum(), on))
        for k in again:
            out[k] = (strokes[k][0], best)
    return out


def _on_the_same_strings(strokes, costs, pitches, starts, strings):
    """Chords, or pairs of notes, that follow each other tend to stay on their strings: the hand slides along the neck.
    Each row of strokes of two notes or more, all with as many notes, gets the ways to play it that cost least together."""
    out, row, known = list(strokes), [], {}

    def settle(row):
        if len({tuple(pitches[i] for i in strokes[k][0]) for k in row}) < 2:
            return
        ways, total, back = [], None, []
        for k in row:
            stroke = strokes[k][0]
            chord = tuple(pitches[i] for i in stroke)
            if chord not in known:
                known[chord] = _ways(chord, strings)
            on = known[chord]
            here = costs[stroke][np.arange(len(stroke)), on].sum(1)
            few = np.argsort(here, kind="stable")[:WAYS]
            on, here = on[few], here[few]
            if total is not None:
                change = total + MOVED * (on[:, None] != ways[-1][None]).any(2)
                back.append(change.argmin(1))
                here = here + change.min(1)
            ways.append(on)
            total = here
        j = int(total.argmin())
        for k, on, before in zip(row[::-1], ways[::-1], back[::-1] + [None]):
            out[k] = (strokes[k][0], tuple(int(s) for s in on[j]))
            j = j if before is None else int(before[j])

    for k, (stroke, _) in enumerate(strokes):
        if len(stroke) < 2:
            continue
        if row and (len(stroke) != len(strokes[row[-1]][0]) or starts[stroke[0]] - starts[strokes[row[-1]][0][0]] > IN_A_ROW):
            settle(row)
            row = []
        row.append(k)
    settle(row)
    return out


def _ways(chord, strings):
    """All ways one hand can play these pitches, one to a string: a row of strings for each."""
    found = [()]
    for p in chord:
        found = [on + (s,) for on in found for s in range(6) if s not in on and 0 <= p - strings[s] <= MAX_FRET]
    found = np.array(found, int).reshape(-1, len(chord))
    frets = np.array(chord) - np.asarray(strings)[found]
    span = np.where(frets > 0, frets, 0).max(1) - np.where(frets > 0, frets, 99).min(1)
    return found[span <= REACH]


def _in_one_hand(worth, frets):
    """[(note, string)] of one stroke: of all hand positions, the one whose notes are worth the most."""
    from scipy.optimize import linear_sum_assignment
    if len(worth) == 1:
        return [(0, int(worth[0].argmax()))]
    best, most = [], -1.0
    for low in sorted(set(frets[(worth > 0) & (frets > 0)])) or [1]:
        reached = np.where((frets == 0) | ((frets >= low) & (frets <= low + REACH)), worth, 0).clip(0)
        note, string = linear_sum_assignment(-reached)
        if reached[note, string].sum() > most + 1e-9:
            most = reached[note, string].sum()
            best = [(i, s) for i, s in zip(note, string) if reached[i, s] > 0]
    return best


def assign(notes, segments=None, beats=None, params=None, heard=None, strings=STANDARD):
    """Returns the notes with "string" (0 = low E) and "fret" added. Notes no
    guitar can play are dropped. `heard(note)` may give what each of the six
    strings costs for a note by ear (fretnet.string_costs); then no note is
    dropped for being awkward to reach: it goes where it is heard."""
    params = {**PARAMS, **(params or {})}
    notes = [n for n in notes if min(strings) <= n["pitch"] <= max(strings) + MAX_FRET]
    if not notes:
        return []
    segs = sorted(segments or [], key=lambda s: s["start"])
    starts = np.array([s["start"] for s in segs]) if segs else np.array([])

    def shape_at(t):
        if not len(starts):
            return None
        k = int(np.searchsorted(starts, t + 0.05)) - 1
        if 0 <= k < len(segs) and segs[k]["end"] > t:
            return segs[k].get("shape")
        return None

    notes = clean(notes, shape_at, params, strings)
    if not notes:
        return []
    gs = groups(notes)
    cands = []
    for g in gs:
        pitches = sorted({notes[i]["pitch"] for i in g})
        if len(pitches) > 6:
            pitches = pitches[:6]
        shape = shape_at(notes[g[0]]["start"])
        costs = {notes[i]["pitch"]: heard(notes[i]) for i in g} if heard else None
        pl = _placements(pitches, shape, params, params["top"], costs, strings)
        while not pl and len(pitches) > 1:
            pitches = pitches[1:]  # drop the lowest (often a wrong bass) and retry
            pl = _placements(pitches, shape, params, params["top"], costs, strings)
        cands.append(pl)
    # Viterbi over groups
    prev_c = None
    deltas, backs, cents = [], [], []
    for k, pl in enumerate(cands):
        if not pl:
            deltas.append(None); backs.append(None); cents.append(None)
            continue
        local = np.array([c for c, _ in pl])
        j = k - 1
        while j >= 0 and deltas[j] is None:
            j -= 1
        if j < 0:
            cent = np.array([_centroid(f, 3.0) for _, f in pl])
            deltas.append(-local); backs.append((None, None)); cents.append(cent)
            continue
        pcent = cents[j]
        cent = np.array([_centroid(f, None) if any(v > 0 for v in f.values()) else np.nan for _, f in pl])
        diff = np.abs(np.nan_to_num(cent[:, None], nan=0) - pcent[None, :])
        diff = np.where(np.isnan(cent)[:, None], 0.0, diff)
        trans = deltas[j][None, :] - params["move"] * diff
        b = trans.argmax(1)
        deltas.append(trans[np.arange(len(pl)), b] - local)
        backs.append((j, b))
        cents.append(np.where(np.isnan(cent), pcent[b], cent))
    # backtrack
    choice = [None] * len(cands)
    last = max((k for k in range(len(cands)) if deltas[k] is not None), default=None)
    if last is None:
        return []
    choice[last] = int(np.argmax(deltas[last]))
    k = last
    while k is not None and backs[k] and backs[k][0] is not None:
        j, b = backs[k]
        choice[j] = int(b[choice[k]])
        k = j
    out = []
    for g, pl, c in zip(gs, cands, choice):
        frets = pl[c][1] if c is not None else {}
        by_pitch = {strings[s] + f: (s, f) for s, f in frets.items()}
        for i in g:
            n = notes[i]
            if n["pitch"] in by_pitch:
                s, f = by_pitch[n["pitch"]]
                out.append({**n, "string": s, "fret": f})
            elif heard:
                can = [s for s in range(6) if 0 <= n["pitch"] - strings[s] <= MAX_FRET]
                s = min(can, key=lambda s: heard(n)[s])
                out.append({**n, "string": s, "fret": n["pitch"] - strings[s]})
    out.sort(key=lambda n: (n["start"], n["string"]))
    return out
