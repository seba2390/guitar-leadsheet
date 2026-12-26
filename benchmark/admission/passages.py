"""Rules for the passages in which only one of a song's guitars plays. For songs whose tab has several guitars: the rest go
through the whole-song rules.

A passage is a stretch of one guitar's track in which no other fretted instrument of the tab sounds or still rings, that the
supplied annotation names too. Everything is measured at the recording's own time, from the separated guitar's spectrum and
the lined-up tab, never from the app's networks. Each function gives numbers for `limits` to judge."""
import re
from dataclasses import dataclass, replace

import numpy as np

from .. import tabs
from . import match, second, tab as of_tab

RING = 1.0     # seconds that another guitar may ring on after its last written note has ended
EARLY = 0.25   # seconds before another guitar's next note at which a passage ends: players and alignment aren't exact
TAIL = 0.5     # seconds that a passage goes on after its own last note
EDGE = 0.1     # seconds within the passage's ends in which no note teaches or counts
SHIFTS = np.r_[np.arange(-2.0, -0.2, 0.15), np.arange(0.25, 2.01, 0.15)]  # where else in time the notes are looked for
LUCK = 0.36    # of the notes are "heard" by chance: match.SURE
REACH = 0.4    # seconds to each side in which the notes' attacks are looked for
FRETTED = r"guitar|gtr|gitar|banjo|mandolin|ukulele|\buke\b|dobro|lap ?steel|pedal ?steel|resonator|\blute\b|bouzouki|sitar"


@dataclass
class Passage:
    track: int     # the guitar's place in the tab, from 1
    first: int     # its first and last bar, from 1, as played, both of them in it
    last: int
    start: float   # seconds of the tab
    end: float


@dataclass
class Heard:
    """What is kept of a recording, so that rules can be tried without listening again."""
    whole: np.ndarray     # loudness ten times a second, of everything
    guitar: np.ndarray    # and of the separated guitar
    spectrum: np.ndarray  # match.spectrum of the separated guitar
    pan: np.ndarray       # second.panned of it
    fps: float
    fit: object           # the tab's align.Fit, refined
    rough: object         # the one before that
    tight: float


def rivals(tab):
    """Every track that could be taken for a guitar once it is separated, whatever its number of strings."""
    known = {id(t) for t in of_tab.guitars(tab)}

    def is_one(t):
        if id(t) in known:
            return True
        if not t.notes or not any(t.tuning) or re.search(of_tab.NOT_PLAYED, t.name) or re.search("bass", t.name, re.I):
            return False
        if re.search(FRETTED, t.name, re.I):
            return True
        if re.search(f"{of_tab.SUNG}|flute", t.name, re.I):
            return False
        return t.program in range(24, 32) or t.program in range(104, 108)
    return [t for t in tab.tracks if is_one(t)]


def _joined(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def alone(tab, track, ring=RING, early=EARLY):
    """[(start, end)] in the tab's seconds in which no rival of `track` sounds, starts or may still ring."""
    busy = _joined((n.start - early, n.end + ring) for t in rivals(tab) if t is not track for n in t.notes)
    out, at = [], 0.0
    for a, b in busy:
        if a > at:
            out.append((at, a))
        at = max(at, b)
    return out + ([(at, tab.duration)] if at < tab.duration else [])


def named(guide, number, tab):
    """[(start, end)] of the annotation's passages of a track, by their bars; none when it is about another tab."""
    if guide.get("total_bars") != len(tab.bars):
        return []
    said = next((g for g in guide["guitars"] if g["track_number"] == number), None)
    return [(tab.bars[p["start_bar"] - 1].start, tab.bars[p["end_bar"] - 1].end) for p in (said or {}).get("isolated_passages", ())
            if 1 <= p["start_bar"] <= p["end_bar"] <= len(tab.bars)]


def find(tab, guide):
    """The passages that both the tab's own notes and the annotation say belong to one guitar alone."""
    out = []
    for track in of_tab.guitars(tab):
        number, notes = tab.tracks.index(track) + 1, np.array([n.start for n in track.notes])
        for a, b in _joined(named(guide, number, tab)):
            for x, y in alone(tab, track):
                x, y = max(a, x), min(b, y)
                own = notes[(notes >= x) & (notes < y)]
                if not len(own):
                    continue
                y = min(y, max(n.end for n in track.notes if x <= n.start < y) + TAIL)
                bars = [i for i, bar in enumerate(tab.bars, 1) if bar.end > x + 1e-6 and bar.start < y - 1e-6]
                out.append(Passage(number, bars[0], bars[-1], float(x), float(y)))
    return out


def notes_in(track, passage, edge=EDGE):
    """The guitar's notes that start inside the passage, away from its ends."""
    return [n for n in track.notes if passage.start + edge <= n.start < passage.end - edge]


def lag(notes, heard):
    """Seconds between where the notes should start and where, taken together, their pitches get louder. The highest of the
    strengths at each distance, averaged over the notes, counts: one note says little, thirty agree within a few hundredths."""
    q, fps = heard.spectrum.astype(np.float32), heard.fps
    rise = np.log1p(20 * q / (np.percentile(q, 99) + 1e-9))
    rise = np.pad(np.maximum(rise[:, 2:] - rise[:, :-2], 0), ((0, 0), (1, 1)))
    grid = np.arange(-REACH, REACH + 0.005, 0.01)
    starts = sorted({(round(n.start, 3), n.midi) for n in notes if match.LOW <= n.midi < match.LOW + len(q)})
    if not starts:
        return REACH
    when = (np.array(heard.fit(np.array([s for s, _ in starts])))[:, None] + grid) * fps
    at = np.clip(when, 0, q.shape[1] - 1.001)
    low, part, row = at.astype(int), at % 1, np.array([m - match.LOW for _, m in starts])[:, None]
    curve = rise[row, low] * (1 - part) + rise[row, low + 1] * part
    curve = (curve / (curve.max(1, keepdims=True) + 1e-6)).mean(0)
    curve = np.convolve(np.pad(curve, 3, "edge"), np.hanning(9)[1:-1] / np.hanning(9).sum(), "valid")
    return float(abs(grid[int(np.argmax(curve))]))


def measure(tab, heard, passage, notes=None, without=()):
    """The passage's numbers. `notes`: instead of its own, to try the rules on something wrong."""
    track = tab.tracks[passage.track - 1]
    notes = notes_in(track, passage) if notes is None else notes
    a, b = float(heard.fit(passage.start)), float(heard.fit(passage.end))
    out = {"seconds": b - a, "notes": len(notes)}
    if not notes or b <= a:
        return out
    hits = lambda some, move=0.0: match.notes_heard(some, heard.spectrum, heard.fps, heard.fit, move)
    right = hits(notes)
    keys = [float(hits([replace(n, midi=n.midi + k) for n in notes]).mean()) for k in (*range(-6, 0), *range(1, 7))]
    away = [float(hits(notes, m).mean()) for m in SHIFTS]
    n = min(len(heard.whole), len(heard.guitar))
    i, j = max(int(a * 10), 0), min(int(b * 10) + 1, n)
    power = lambda x: float((x[i:j].astype(float) ** 2).mean()) + 1e-12
    x = np.arange(passage.start, passage.end, 0.1)
    off = heard.rough(x) - heard.rough.pace * x
    one, played = tabs.Tab("", "", "", [], [], [], [], 0, [tabs.Track("Guitar", track.tuning, track.capo, notes, 25)]), {}
    for m in notes:
        played.setdefault(round(m.start, 3), set()).add(m.midi)
    return {**out, "heard": float(right.mean()), "in_time": match.in_time(notes, right) if len(notes) >= 8 else 0.0,
            "pitch": float(right.mean()) - max(keys), "elsewhere": float(right.mean() - np.mean(away)),
            "lag": lag(notes, heard), "sure": (float(right.mean()) - LUCK) / (LUCK * (1 - LUCK) / len(notes)) ** 0.5, "level": 10 * np.log10(power(heard.guitar) / power(heard.whole)) if j > i else -99.0,
            "jump": float(off.max() - off.min()) if len(off) else 0.0, "strings": len(track.tuning), "unplayable": of_tab.unplayable(one),
            "different": len({frozenset(v) for v in played.values()}), **second.signs(tab, track, heard.spectrum, heard.pan, heard.fps, heard.fit, passage.start, passage.end, without)}


def of_song(tab, heard, guide):
    """[(Passage, its numbers)] of a song with several guitars; nothing of one with a single guitar, which has its own rules."""
    return [(p, measure(tab, heard, p)) for p in find(tab, guide)] if len(of_tab.guitars(tab)) > 1 else []
