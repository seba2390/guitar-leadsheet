"""Map sounding notes to a playable guitar fingering (string + fret per note)."""
from collections import Counter

TUNING = (40, 45, 50, 55, 59, 64)  # E2 A2 D3 G3 B3 E4, string 6 -> 1
MAX_FRET = 15
MAX_SPAN = 4


def pick_voicing_notes(seg_notes, max_notes=5, min_share=0.07):
    """The distinct pitches that carry the chord: salient ones, plus the bass."""
    by_pitch = Counter()
    for n in seg_notes:
        by_pitch[n["pitch"]] += n["w"]
    total = sum(by_pitch.values())
    if not total:
        return []
    keep = [p for p, w in by_pitch.most_common() if w / total >= min_share][:max_notes]
    lowest = min(by_pitch)
    if by_pitch[lowest] / total >= min_share / 2 and lowest not in keep:
        keep.append(lowest)
    return sorted(set(keep))


def fingering(pitches):
    """Assign ascending pitches to ascending strings with the most compact shape.

    Returns a tuple of 6 entries (string 6 -> 1): fret number or None (muted).
    Drops the weakest-placed upper notes if no playable shape exists.
    """
    pitches = sorted(pitches)
    while pitches:
        best = _search(pitches)
        if best:
            return best
        # drop a non-bass note closest to another (likely a duplicate/overtone)
        if len(pitches) == 1:
            return None  # (0.1.1 looped forever here on a note above the 15th fret)
        if len(pitches) <= 2:
            pitches = pitches[:1]
        else:
            gaps = [(pitches[i + 1] - pitches[i], i + 1) for i in range(len(pitches) - 1)]
            pitches.pop(min(gaps)[1])
    return None


def _search(pitches):
    best = None

    def rec(i, string_lo, frets):
        nonlocal best
        if i == len(pitches):
            fretted = [f for f in frets.values() if f > 0]
            span = (max(fretted) - min(fretted)) if fretted else 0
            if span > MAX_SPAN - 1:
                return
            low = min(fretted) if fretted else 0
            strings = sorted(frets)
            gaps = sum(strings[k + 1] - strings[k] - 1 for k in range(len(strings) - 1))
            cost = span * 2 + low * 0.25 + gaps * 0.6
            if best is None or cost < best[0]:
                best = (cost, dict(frets))
            return
        for s in range(string_lo, 6):
            f = pitches[i] - TUNING[s]
            if 0 <= f <= MAX_FRET:
                frets[s] = f
                rec(i + 1, s + 1, frets)
                del frets[s]

    rec(0, 0, {})
    if not best:
        return None
    return tuple(best[1].get(s) for s in range(6))


def terse(shape):
    """LilyPond fret-diagram-terse string, low E first: 'x;5;3;3;3;x;'."""
    return "".join(("x" if f is None else ("o" if f == 0 else str(f))) + ";" for f in shape)


def tab_text(shape):
    """Human-readable 'x-5-3-3-3-x' (low E -> high E)."""
    return "-".join("x" if f is None else str(f) for f in shape)
