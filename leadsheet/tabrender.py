"""Tablature output: quantize the placed notes onto the beat grid and write them
as LilyPond (a notation staff over a tab staff) and as plain-text tab.
"""
from collections import defaultdict

import numpy as np

TUNING = (40, 45, 50, 55, 59, 64)
LY_SHARP = ["c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b"]
LY_FLAT = ["c", "des", "d", "ees", "e", "f", "ges", "g", "aes", "a", "bes", "b"]


def grid(tab_notes, beats, beat_pos, bpb, subdiv=4):
    """Notes -> {slot: {string: (fret, pitch, slots_long)}} on a `subdiv`-per-beat grid,
    slot 0 = the first downbeat at or before the first note. Returns (slots, n_slots, first_beat)."""
    beats = np.asarray(beats, float)
    if len(beats) < 2 or not tab_notes:
        return {}, 0, 0
    ibi = float(np.median(np.diff(beats)))
    ext = np.append(beats, beats[-1] + ibi * np.arange(1, 9))
    first_note = min(n["start"] for n in tab_notes)
    downs = [i for i, p in enumerate(beat_pos) if p == 1]
    k = int(np.searchsorted(beats, first_note + 0.05)) - 1
    k = max(k, 0)
    first = max([d for d in downs if d <= k], default=k - ((beat_pos[k] - 1) if k < len(beat_pos) else 0))
    # a pickup before the first downbeat counts back from it (first < 0), so
    # bar lines stay on the downbeats

    def to_slot(t):
        j = int(np.searchsorted(ext, t)) - 1
        j = min(max(j, 0), len(ext) - 2)
        frac = (t - ext[j]) / (ext[j + 1] - ext[j])
        s = (j - first) * subdiv + int(round(frac * subdiv))
        return s

    slots = defaultdict(dict)
    for n in tab_notes:
        if n.get("string") is None:
            continue
        s0 = to_slot(n["start"])
        if s0 < 0:
            continue
        s1 = max(to_slot(n["end"]), s0 + 1)
        cur = slots[s0].get(n["string"])
        if cur is None or n.get("amp", 0) > cur[3]:
            slots[s0][n["string"]] = (n["fret"], n["pitch"], s1 - s0, n.get("amp", 0))
    n_slots = (max(slots) + 1) if slots else 0
    bar = bpb * subdiv
    n_slots = ((n_slots + bar - 1) // bar) * bar
    return dict(slots), n_slots, first


DUR = [(16, "1"), (12, "2."), (8, "2"), (6, "4."), (4, "4"), (3, "8."), (2, "8"), (1, "16")]


def _durs(n16):
    out = []
    while n16 > 0:
        for n, d in DUR:
            if n <= n16:
                out.append(d)
                n16 -= n
                break
    return out


def _split(pos, length, bar):
    out = []
    while length > 0:
        room = bar - pos % bar
        take = min(room, length)
        out.append(take)
        pos += take
        length -= take
    return out


def _split_beats(pos, length, beat):
    """Pieces that don't cross beat lines unless they start on one (readable rhythm)."""
    out = []
    while length > 0:
        if pos % beat:
            take = min(beat - pos % beat, length)
        else:
            take = length
        out.append(take)
        pos += take
        length -= take
    return out


def lily_music(slots, n_slots, bpb, flats, subdiv=4):
    """One voice: chords/notes with string numbers, held until the next onset."""
    names = LY_FLAT if flats else LY_SHARP
    bar = bpb * subdiv
    onsets = sorted(slots)
    tokens = []
    pos = 0

    def pitch(m):
        o = m // 12 - 4
        return names[m % 12] + ("'" * o if o > 0 else "," * (-o))

    def emit(event, start, length, rest):
        pieces = []
        for chunk in _split(start, length, bar):
            pieces.extend(_split_beats(start + sum(pieces), chunk, subdiv) if rest else [chunk])
        out = []
        p = start
        for i, piece in enumerate(pieces):
            ds = _durs(piece)
            for j, d in enumerate(ds):
                if rest:
                    out.append(f"r{d}")
                else:
                    tie = "~" if (i < len(pieces) - 1 or j < len(ds) - 1) else ""
                    out.append(f"{event}{d}{tie}")
            p += piece
        return out

    for k, s in enumerate(onsets):
        if s > pos:
            tokens += emit(None, pos, s - pos, True)
        nxt = onsets[k + 1] if k + 1 < len(onsets) else n_slots
        held = max(v[2] for v in slots[s].values())
        length = max(1, min(nxt - s, max(held, 1)))
        notes = sorted(slots[s].items(), key=lambda kv: kv[1][1])
        ev = "<" + " ".join(f"{pitch(v[1])}\\{6 - st}" for st, v in notes) + ">"
        tokens += emit(ev, s, length, False)
        pos = s + length
    if pos < n_slots:
        tokens += emit(None, pos, n_slots - pos, True)
    return " ".join(tokens)


def lily_score(tab_notes, beats, beat_pos, bpb, flats, key_name, mode, bpm, subdiv=4):
    slots, n_slots, _ = grid(tab_notes, beats, beat_pos, bpb, subdiv)
    if not slots:
        return ""
    music = lily_music(slots, n_slots, bpb, flats, subdiv)
    return (
        "\\score {\n"
        "  \\new StaffGroup <<\n"
        f"    \\new Staff \\with {{ \\omit StringNumber }} {{ \\clef \"treble_8\" \\key {key_name} \\{mode} "
        f"\\time {bpb}/4 {music} \\bar \"|.\" }}\n"
        f"    \\new TabStaff {{ \\time {bpb}/4 {music} }}\n"
        "  >>\n"
        "  \\layout { indent = 0 \\context { \\Score \\override BarNumber.font-size = #-3 } }\n"
        "}\n"
    )


def ascii_tab(tab_notes, beats, beat_pos, bpb, bars_per_line=4, subdiv=4):
    """Plain-text tab, high E on top, one column per 16th."""
    slots, n_slots, _ = grid(tab_notes, beats, beat_pos, bpb, subdiv)
    if not slots:
        return ""
    names = ["E", "A", "D", "G", "B", "e"]
    bar = bpb * subdiv
    n_bars = n_slots // bar
    lines = []
    for b0 in range(0, n_bars, bars_per_line):
        rows = {s: names[s] + "|" for s in range(6)}
        for b in range(b0, min(b0 + bars_per_line, n_bars)):
            for k in range(bar):
                col = slots.get(b * bar + k, {})
                w = max([len(str(v[0])) for v in col.values()] + [1])
                for s in range(6):
                    cell = str(col[s][0]) if s in col else ""
                    rows[s] += cell.ljust(w, "-") + "-"
            for s in range(6):
                rows[s] += "|"
        lines.append("\n".join(rows[s] for s in range(5, -1, -1)))
    return "\n\n".join(lines)


def tab_data(tab_notes, beats, beat_pos, bpb, segments=(), subdiv=4):
    """The tab for the app to engrave: per bar, its notes as [column, string,
    fret, columns long] (string 0 = low E) and the chords that start in it as
    [column, name]. One column per 16th (per 8th with subdiv 3)."""
    slots, n_slots, first = grid(tab_notes, beats, beat_pos, bpb, subdiv)
    bar = bpb * subdiv
    n_bars = n_slots // bar if slots else 0
    bars = [{"notes": [], "chords": []} for _ in range(n_bars)]
    for slot, col in sorted(slots.items()):
        b, k = divmod(slot, bar)
        if b < n_bars:
            for string, (fret, _pitch, length, _amp) in sorted(col.items()):
                bars[b]["notes"].append([k, string, int(fret), int(length)])
    for seg in segments:
        slot = (seg["b0"] - first) * subdiv
        if slot < 0:
            continue
        b, k = divmod(slot, bar)
        if b < n_bars:
            bars[b]["chords"].append([k, seg["chord"]])
    return {"subdiv": subdiv, "beats_per_bar": bpb, "bars": bars}
