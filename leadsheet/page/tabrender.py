"""Tablature output: put the placed notes on the beat grid and write them as
LilyPond (a notation staff over a tab staff, chord names above) and as plain text.
"""
from collections import defaultdict

import numpy as np

from ..guitar.tuning import STANDARD
from ..harmony import spelling

STRUM_S = 0.045        # notes this close together were struck together
SWING_AT = 2 / 3       # where in the beat a swung off-beat eighth falls
BARS_OF_SLASHES = 4    # to a line
EMPTY_BARS = 4         # this many bars or more without a note are folded into one rest


def strums(tab_notes, window=STRUM_S):
    """Notes struck together, as lists. A strum may take longer than `window` from
    first to last string, as long as each string follows the one before closely
    and no string sounds twice."""
    out = []
    for n in sorted((n for n in tab_notes if n.get("string") is not None), key=lambda n: n["start"]):
        if out:
            g = out[-1]
            if (n["start"] - g[-1]["start"] <= window * 0.6 and n["start"] - g[0]["start"] <= window * 2
                    or n["start"] - g[0]["start"] <= window) and all(m["string"] != n["string"] for m in g):
                g.append(n)
                continue
        out.append([n])
    return out


def _snap(frac, subdiv, swing):
    """A position within the beat (0..1) -> grid slot. The finest slots (the odd
    sixteenths) need to be hit more squarely than eighths and beats."""
    if swing:
        frac = frac * 0.5 / SWING_AT if frac < SWING_AT else 0.5 + (frac - SWING_AT) * 0.5 / (1 - SWING_AT)
    x = frac * subdiv
    k = int(np.floor(x + 0.5))
    if subdiv == 4 and k % 2 and abs(x - k) > 0.42:
        k += 1 if x > k else -1
    return k


def grid(tab_notes, beats, beat_pos, bpb, subdiv=4, first=None, swing=False):
    """Notes -> {slot: {string: (fret, pitch, slots_long, amp)}} on a `subdiv`-per-beat
    grid. Slot 0 is beat number `first`: by default the last downbeat before the
    music. Returns (slots, n_slots, first), n_slots filling the last bar."""
    beats = np.asarray(beats, float)
    if len(beats) < 2 or not tab_notes:
        return {}, 0, 0
    ibi = float(np.median(np.diff(beats)))
    ext = np.append(beats, beats[-1] + ibi * np.arange(1, 9))
    if first is None:
        first = first_bar_beat(beats, beat_pos, min(n["start"] for n in tab_notes))

    def to_slot(t):
        j = min(max(int(np.searchsorted(ext, t, side="right")) - 1, 0), len(ext) - 2)
        frac = (t - ext[j]) / (ext[j + 1] - ext[j])
        return (j - first) * subdiv + _snap(min(max(frac, 0.0), 1.0), subdiv, swing)

    slots = defaultdict(dict)
    for g in strums(tab_notes):
        s0 = max(to_slot(float(np.median([n["start"] for n in g]))), 0)
        for n in g:
            s1 = max(to_slot(n["end"]), s0 + 1)
            cur = slots[s0].get(n["string"])
            if cur is None or n.get("amp", 0) > cur[3]:
                slots[s0][n["string"]] = (n["fret"], n["pitch"], s1 - s0, n.get("amp", 0))
    bar = bpb * subdiv
    n_slots = (max(slots) + bar) // bar * bar if slots else 0
    return dict(slots), n_slots, first


def first_bar_beat(beats, beat_pos, t):
    """The beat number that starts the bar in which time t falls (negative when
    that bar starts before the first beat)."""
    k = max(int(np.searchsorted(np.asarray(beats, float), t + 0.05)) - 1, 0)
    return k - (beat_pos[k] - 1)


# ---- note values

SIMPLE = {16: "1", 12: "2.", 8: "2", 6: "4.", 4: "4", 3: "8.", 2: "8", 1: "16"}
COMPOUND = {12: "1.", 6: "2.", 3: "4.", 2: "4", 1: "8"}


def values(pos, length, bar, subdiv=4):
    """The note values for `length` slots from `pos`, tied where the bar or the
    beat has to show: off-beat notes stop at the next beat, and nothing but a
    note from the bar's start hides the middle of a 4/4 bar. -> [(slots, value)]"""
    table = COMPOUND if subdiv == 3 else SIMPLE
    out = []
    while length > 0:
        p = pos % bar
        left = min(length, bar - p)
        off = p % subdiv
        half = bar // 2 if (bar // subdiv) % 2 == 0 else bar
        if off:
            take = min(left, subdiv - off)
            if subdiv == 4 and off == 2 and left == 4 and p + 4 != half + 2:
                take = 4  # the plain syncopated quarter: eighth, quarter, eighth
        else:
            room = left if p == 0 else min(left, half - p if p < half else bar - p)
            fits = [n for n in table if n <= room and (n >= subdiv or n == room or room < subdiv)]
            take = max(fits)
            if subdiv == 4 and take == 6 and p % 8:
                take = 4  # a dotted quarter only from beats 1 and 3
        if take not in table:
            take = max(n for n in table if n <= take)
        out.append((take, table[take]))
        pos += take
        length -= take
    return out


def lily_music(slots, start, n_slots, bpb, key, subdiv=4, chord_at=None):
    """One voice from slot `start`: chords and notes with string numbers. A note
    rings until the next one; a rest is written only where a beat or more is silent."""
    bar = bpb * subdiv
    onsets = [s for s in sorted(slots) if start <= s < n_slots]
    tokens = []

    def emit(event, pos, length):
        vals = values(pos, length, bar, subdiv)
        for i, (n, d) in enumerate(vals):
            tokens.append(f"r{d}" if event is None else event + d + ("~" if i < len(vals) - 1 else ""))
            pos += n
            if pos % bar == 0:
                tokens.append("|\n     ")

    pos = start
    if onsets and onsets[0] > pos:
        emit(None, pos, onsets[0] - pos)
    elif not onsets:
        emit(None, pos, n_slots - pos)
    for s, nxt in zip(onsets, onsets[1:] + [n_slots]):
        held = s + max(v[2] for v in slots[s].values())
        end = nxt
        if nxt - held >= subdiv:
            stop = -(-held // subdiv) * subdiv  # the beat after it stops
            if nxt - stop >= subdiv:
                end = max(stop, s + 1)
        chord = chord_at(s) if chord_at else None
        notes = sorted(slots[s].items(), key=lambda kv: kv[1][1])
        ev = "<" + " ".join(
            f"{spelling.ly_pitch(v[1], spelling.note_fifths(v[1] % 12, key, chord))}\\{6 - st}"
            for st, v in notes) + ">"
        emit(ev, s, end - s)
        if end < nxt:
            emit(None, end, nxt - end)
    return " ".join(tokens)


def empty_stretches(slots, n_slots, bar):
    """Runs of EMPTY_BARS or more whole bars in which no note starts: [(bar, bar after)]."""
    played = {s // bar for s in slots}
    out, b, n = [], 0, n_slots // bar
    while b < n:
        e = b
        while e < n and e not in played:
            e += 1
        if e - b >= EMPTY_BARS:
            out.append((b, e))
        b = max(e, b + 1)
    return out


def bar_runs(slots, n_slots, bar, start=0, chord_bars=()):
    """The bars as runs of one kind: [(bar, bar after, "notes" | "slashes" | "rest")].
    Two bars or more without a note are slashes under their chords, or a rest
    where no chord sounds either."""
    n = n_slots // bar
    played = {0} if start else set()
    for s, col in slots.items():
        played.add(s // bar)
        end = s + max(v[2] for v in col.values())
        played |= set(range(s // bar, min((end - bar // 4 - 1) // bar, n - 1) + 1))  # held on into it
    out, b = [], 0
    while b < n:
        e = b + 1
        if b in played:
            while e < n and e in played:
                e += 1
            kind = "notes"
        else:
            while e < n and e not in played and (e in chord_bars) == (b in chord_bars):
                e += 1
            kind = "slashes" if b in chord_bars else "rest"
            if e - b == 1:
                kind = "notes"  # a single silent bar is just a rest in the music
        if out and out[-1][2] == kind == "notes":
            out[-1] = (out[-1][0], e, kind)
        else:
            out.append((b, e, kind))
        b = e
    return out


def bars_per_line(slots, bar):
    """How many bars fit on a line and stay readable: four, fewer when they are full."""
    per_bar = defaultdict(int)
    for s in slots:
        per_bar[s // bar] += 1
    busy = float(np.percentile(list(per_bar.values()), 80)) if per_bar else 1
    return int(np.clip(36 // max(busy, 1), 2, 4))


def lily_score(slots, n_slots, bpb, key, key_sig, time_sig, subdiv=4, pickup=0, chords=(),
               chord_at=None, chord_bars=(), strings=STANDARD):
    """The tab score. Slots below 0 are not possible: with a pickup of `pickup`
    beats, bar 0 is the pickup's bar and the music starts inside it.
    `chords`: [(slot, markup)] to print above; `chord_bars`: the bars in which a
    chord sounds, which get slashes where the guitar itself is silent;
    `strings`: what the open ones sound."""
    if not slots:
        return ""
    bar = bpb * subdiv
    unit = 8 if subdiv == 3 else 16
    start = bar - pickup * subdiv if pickup else 0
    per_line = bars_per_line(slots, bar)
    staff, tab, pos, folded, light = [], [], start, set(), set()
    for b0, b1, kind in bar_runs(slots, n_slots, bar, start, chord_bars):
        if kind == "notes":
            staff.append(lily_music(slots, pos, b1 * bar, bpb, key, subdiv, chord_at))
            tab.append(staff[-1])
        elif kind == "slashes":
            beat = "4." if subdiv == 3 else "4"
            staff.append("\\improvisationOn \\omit Stem " + f"{f'b{beat} ' * bpb}| " * (b1 - b0)
                         + "\\improvisationOff \\undo \\omit Stem\n     ")
            tab.append(f"s{unit}*{bar} | " * (b1 - b0))
            light |= set(range(b0, b1))
        else:
            staff.append(f"R{unit}*{(b1 - b0) * bar} |\n     ")
            tab.append(staff[-1])
            folded |= set(range(b0 + 1, b1))
        pos = b1 * bar
    staff, tab = " ".join(staff), " ".join(tab)
    # chord names (and line breaks) on a line of their own, on the same clock;
    # every line starts with the chord it is in
    marks = {max(s, start): m for s, m in chords if s < n_slots and s // bar not in folded}
    bar_starts = [b * bar for b in range(1 if start else 0, n_slots // bar) if b not in folded]
    points = sorted(set(marks) | {start} | set(bar_starts))
    names, full, current = [], 0.0, None
    for a, b in zip(points, points[1:] + [n_slots]):
        current = marks.get(a, current)
        mark = marks.get(a)
        if a in bar_starts:
            width = 1 / BARS_OF_SLASHES if a // bar in light else 1 / per_line
            if full + width > 1.001:
                names.append("\\break")
                full = 0.0
                mark = current if a // bar in chord_bars else mark
            full += width
        names.append(f"s{unit}*{b - a}" + (f"^\\markup {{ {mark} }}" if mark else ""))
    partial = f"\\partial {unit}*{pickup * subdiv} " if pickup else ""
    head = f"\\time {time_sig} {partial}"
    return (
        "\\score {\n"
        "  <<\n"
        f"    \\new Dynamics {{ {head}{' '.join(names)} }}\n"
        "    \\new StaffGroup \\with { systemStartDelimiter = #'SystemStartBar } <<\n"
        "      \\new Staff \\with { \\omit StringNumber } {\n"
        f"      \\clef \"treble_8\" \\key {key_sig} {head}\n      {staff}\\bar \"|.\" }}\n"
        "      \\new TabStaff \\with { stringTunings = \\stringTuning <"
        f"{' '.join(spelling.ly_pitch(p, spelling.note_fifths(p % 12, 0)) for p in strings)}> }} {{ \\clef moderntab\n"
        f"      {head}\n      {tab}\\bar \"|.\" }}\n"
        "    >>\n"
        "  >>\n"
        "  \\layout {\n"
        "    indent = 0\n"
        "    #(layout-set-staff-size 16)\n"
        "    \\context { \\Score\n"
        "      skipBars = ##t\n"
        "      \\override NonMusicalPaperColumn.line-break-permission = ##f\n"
        "      \\override BarNumber.break-visibility = ##(#f #f #t)\n"
        "      \\override BarNumber.font-size = #-1\n"
        "      \\override MultiMeasureRest.expand-limit = #1\n"
        "      \\override MetronomeMark.padding = #1.4\n"
        "      \\override BarNumber.font-shape = #'italic\n"
        "      \\override SpacingSpanner.base-shortest-duration = #(ly:make-moment 1/16)\n"
        "    }\n"
        "    \\context { \\Dynamics\n"
        "      \\override VerticalAxisGroup.nonstaff-relatedstaff-spacing = "
        "#'((basic-distance . 5) (padding . 1.2))\n"
        "      \\override TextScript.self-alignment-X = #LEFT\n"
        "      \\override TextScript.font-shape = #'upright\n"
        "    }\n"
        "    \\context { \\TabStaff\n"
        "      \\hideSplitTiedTabNotes\n"
        "      \\RemoveAllEmptyStaves\n"
        "      \\override StaffSymbol.thickness = #0.6\n"
        "      \\override TabNoteHead.font-family = #'sans\n"
        "      \\override TabNoteHead.font-size = #-1.5\n"
        "      \\override TabNoteHead.font-series = #'medium\n"
        "    }\n"
        "  }\n"
        "}\n"
    )


def ascii_tab(slots, n_slots, bpb, chords=(), per_line=4, subdiv=4, first_bar=1):
    """Plain-text tab, high E on top, one column per grid slot, with the bar
    numbers and chord names on a line above each system."""
    if not slots:
        return ""
    names = ["E", "A", "D", "G", "B", "e"]
    bar = bpb * subdiv
    n_bars = n_slots // bar
    at = dict(chords)
    systems = []
    lines, b = [], 0  # (first bar, bar after, any notes)
    for e0, e1 in empty_stretches(slots, n_slots, bar) + [(n_bars, None)]:
        lines += [(k, min(k + per_line, e0), True) for k in range(b, e0, per_line)]
        if e1:
            lines.append((e0, e1, False))
            b = e1
    for b0, b1, played in lines:
        if not played:
            names_in = [name for s, name in chords if b0 <= s // bar < b1]
            systems.append(f"  {first_bar + b0}-{first_bar + b1 - 1}: no guitar heard"
                           + (f" ({'  '.join(names_in)})" if names_in else ""))
            continue
        rows = {s: names[s] + "|" for s in range(6)}
        numbers, above = "  ", "  "
        for b in range(b0, b1):
            numbers = numbers.ljust(len(rows[0])) + str(first_bar + b)
            for s in range(6):
                rows[s] += "-"
            for k in range(bar):
                slot = b * bar + k
                if slot in at:
                    pad = len(rows[0])
                    above = above.ljust(pad) if len(above) <= pad else above + " "
                    above += at[slot]
                col = slots.get(slot, {})
                w = max([len(str(v[0])) for v in col.values()] + [1])
                for s in range(6):
                    rows[s] += (str(col[s][0]) if s in col else "").ljust(w + 1, "-")
            for s in range(6):
                rows[s] += "|"
        head = [numbers.rstrip()] + ([above.rstrip()] if above.strip() else [])
        systems.append("\n".join(head + [rows[s] for s in range(5, -1, -1)]))
    return "\n\n".join(systems)


def tab_data(slots, n_slots, bpb, chords=(), subdiv=4, first_bar=1):
    """The tab for the app to engrave: per bar, its notes as [column, string,
    fret, columns long] (string 0 = low E) and the chords that start in it as
    [column, name]. One column per 16th (per 8th with subdiv 3). The first bar
    is number `first_bar`: 0 when the music starts with a pickup."""
    bar = bpb * subdiv
    n_bars = n_slots // bar if slots else 0
    bars = [{"notes": [], "chords": []} for _ in range(n_bars)]
    for slot, col in sorted(slots.items()):
        b, k = divmod(slot, bar)
        if b < n_bars:
            for string, (fret, _pitch, length, _amp) in sorted(col.items()):
                bars[b]["notes"].append([k, string, int(fret), int(length)])
    for slot, name in chords:
        b, k = divmod(slot, bar)
        if 0 <= b < n_bars:
            bars[b]["chords"].append([k, name])
    return {"subdiv": subdiv, "beats_per_bar": bpb, "first_bar": first_bar, "bars": bars}
