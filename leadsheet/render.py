"""Write the lead sheet as LilyPond (-> PDF + MIDI) and a Markdown summary."""
import re
import subprocess
from pathlib import Path

from . import tabrender

TUNING = (40, 45, 50, 55, 59, 64)  # E2 A2 D3 G3 B3 E4, string 6 -> 1


def terse(shape):
    """LilyPond fret-diagram-terse string, low E first: 'x;5;3;3;3;x;'."""
    return "".join(("x" if f is None else ("o" if f == 0 else str(f))) + ";" for f in shape)


def tab_text(shape):
    """Human-readable 'x-5-3-3-3-x' (low E -> high E)."""
    return "-".join("x" if f is None else str(f) for f in shape)

LY_SHARP = ["c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b"]
LY_FLAT = ["c", "des", "d", "ees", "e", "f", "ges", "g", "aes", "a", "bes", "b"]
def ly_pitch(midi: int, flats: bool) -> str:
    name = (LY_FLAT if flats else LY_SHARP)[midi % 12]
    octave = midi // 12 - 4  # c' (middle C, MIDI 60) -> 1
    return name + ("'" * octave if octave > 0 else "," * (-octave))


def ly_durations(sixteenths: int):
    table = [(16, "1"), (12, "2."), (8, "2"), (6, "4."), (4, "4"), (3, "8."), (2, "8"), (1, "16")]
    out = []
    while sixteenths > 0:
        for n, d in table:
            if n <= sixteenths:
                out.append(d)
                sixteenths -= n
                break
    return out


def _split_at_bars(start16, length16, bar16):
    """Split a span (in 16ths from the first downbeat) at barlines."""
    pieces, pos, left = [], start16, length16
    while left > 0:
        room = bar16 - (pos % bar16)
        take = min(room, left)
        pieces.append(take)
        pos += take
        left -= take
    return pieces


def chord_event(shape, flats):
    notes = [
        f"{ly_pitch(TUNING[s] + f, flats)}\\{6 - s}"
        for s, f in enumerate(shape) if f is not None
    ]
    return "<" + " ".join(notes) + ">"


GREY = "#(rgb-color 0.45 0.46 0.44)"
CELLS_PER_ROW = 8
BARS_PER_LINE = 4


def _accidental(acc: str) -> str:
    glyph = "\\flat" if acc == "b" else "\\sharp"
    return f"\\raise #0.5 \\fontsize #-3 {glyph}"


def _extension(text: str) -> str:
    """'7(b13)' -> concat of text and flat/sharp glyphs."""
    parts = []
    for piece in re.split(r"([b#])(?=\d)", text):
        if piece in ("b", "#"):
            parts.append(_accidental(piece))
        elif piece:
            parts.append('"' + piece + '"')
    return "\\concat { " + " ".join(parts) + " }"


def chord_markup(name: str) -> str:
    """A jazz-style chord symbol: root, accidental glyph, raised extensions, slash bass."""
    m = re.match(r"^([A-G])([b#]?)(.*)$", name)
    if not m:
        return '"' + name + '"'
    root, acc, rest = m.groups()
    bass = ""
    m_bass = re.search(r"/([A-G][b#]?)$", rest)
    if m_bass:
        rest, bass = rest[: m_bass.start()], m_bass.group(1)
    parts = ['"' + root + '"']
    if acc:
        parts.append(_accidental(acc))
    if rest.startswith("m") and not rest.startswith("maj"):
        parts.append('"m"')
        rest = rest[1:]
    if rest:
        parts.append("\\super " + _extension(rest))
    if bass:
        bm = re.match(r"^([A-G])([b#]?)$", bass)
        parts.append('"/"')
        if bm:
            parts.append('"' + bm.group(1) + '"')
            if bm.group(2):
                parts.append(_accidental(bm.group(2)))
        else:
            parts.append('"' + bass + '"')
    return "\\concat { " + " ".join(parts) + " }"


def _shape_text(shape) -> str:
    return " ".join("x" if f is None else str(f) for f in shape)


FRET_DETAILS = (
    "\\override #'(size . 1.25) "
    "\\override #'(fret-diagram-details . ((finger-code . none) (dot-radius . 0.36) "
    "(top-fret-thickness . 3.5) (string-thickness-factor . 0) (xo-font-magnification . 0.42) "
    "(fret-label-font-mag . 0.42) (label-dir . -1) (number-type . custom) "
    "(fret-label-custom-format . \"~afr\") (fret-count . 4)))"
)


def _chord_cell(c) -> str:
    return (
        "\\hcenter-in #12.5 \\center-column { "
        f"\\sans \\fontsize #1.5 {chord_markup(c['chord'])} \\vspace #0.35 "
        f"{FRET_DETAILS} \\fret-diagram-terse \"{terse(c['shape'])}\" \\vspace #0.25 "
        f"\\sans \\fontsize #-3.5 \\with-color {GREY} \"{_shape_text(c['shape'])}\" }}"
    )


def _heading(title: str, hint: str = "") -> str:
    hint_m = f" \\hspace #1.5 \\sans \\fontsize #-2 \\with-color {GREY} \"{hint}\"" if hint else ""
    return f"\\markup \\line {{ \\sans \\bold \\fontsize #0.5 \"{title}\"{hint_m} }}"


def _time_sig(meta):
    """('6/8', '4.') for compound meters, ('4/4', '4') otherwise."""
    bpb = meta["beats_per_bar"]
    if meta.get("beat_unit") == 8:
        return f"{bpb * 3}/8", "4."
    return f"{bpb}/4", "4"


def _chart(meta, segments, key_name, mode) -> str:
    """Slash notation, one slash per beat, the chord symbol where it changes."""
    bpb = meta["beats_per_bar"]
    time_sig, beat_dur = _time_sig(meta)
    pickup = meta.get("pickup_beats", 0)
    beats = []  # (name markup or None, uncertain)
    for seg in segments:
        mark = chord_markup(seg["chord"])
        beats.append((mark, seg.get("uncertain", False)))
        beats.extend([(None, False)] * (seg["beats"] - 1))
    # Fill the last bar.
    while (len(beats) - pickup) % bpb:
        beats.append((None, False))
    tokens, bar_count = [], 0
    current, line_start = None, True
    for i, (mark, unsure) in enumerate(beats):
        tok = "b'" + beat_dur
        if mark:
            current = (mark, unsure)
            color = f"\\with-color {GREY} " if unsure else ""
            tok += f"^\\markup {{ \\sans \\fontsize #2.5 {color}{mark} }}"
        elif line_start and current:
            # A chord carried over a line break is shown again, in parentheses.
            tok += (f"^\\markup {{ \\sans \\fontsize #2.5 \\with-color {GREY} "
                    f"\\concat {{ \"(\" {current[0]} \")\" }} }}")
        line_start = False
        tokens.append(tok)
        pos = i + 1 - pickup
        if pos > 0 and pos % bpb == 0:
            bar_count += 1
            tokens.append("|")
            if bar_count % BARS_PER_LINE == 0 and i + 1 < len(beats):
                tokens.append("\\break")
                line_start = True
    partial = f"\\partial {beat_dur}*{pickup} " if pickup else ""
    lines = " ".join(tokens)
    return (
        "\\score {\n"
        "  \\new Staff {\n"
        f"    \\clef treble \\key {key_name} \\{mode} \\time {time_sig} {partial}\n"
        "    \\improvisationOn\n"
        f"    {lines}\n"
        "    \\bar \"|.\"\n"
        "  }\n"
        "  \\layout {\n"
        "    indent = 0\n"
        "    \\context { \\Score\n"
        "      \\override NonMusicalPaperColumn.line-break-permission = ##f\n"
        "      \\override BarNumber.break-visibility = ##(#f #f #t)\n"
        "      \\override BarNumber.font-size = #-3\n"
        f"      \\override BarNumber.color = {GREY}\n"
        "      \\override BarNumber.font-family = #'sans\n"
        "      \\override SpacingSpanner.uniform-stretching = ##t\n"
        "      \\override TextScript.staff-padding = #2.2\n"
        "      \\override TextScript.self-alignment-X = #LEFT\n"
        "    }\n"
        "  }\n"
        "}\n"
    )


def _pattern_score(pattern, bpb, time_sig=None) -> str:
    unit = 2 if pattern.get("subdiv") == 3 else 1  # compound meters: slots are eighths
    time_sig = time_sig or f"{bpb}/4"

    def voice(slots, pitch):
        """Each hit lasts until the next one: readable rhythm instead of 16th rests."""
        hits = [i for i, s in enumerate(slots) if s]
        if not hits:
            return " ".join(f"r{d}" for d in ly_durations(len(slots) * unit))
        out = [f"r{d}" for d in ly_durations(hits[0] * unit)]
        for a, b in zip(hits, hits[1:] + [len(slots)]):
            out.append(" ~ ".join(f"{pitch}{d}" for d in ly_durations((b - a) * unit)))
        return " ".join(out)

    # In a markup, so that it can be centred on the page like the chords.
    return (
        "\\markup \\fill-line { \\score {\n"
        f"  \\new RhythmicStaff {{ \\time {time_sig} << \\new Voice {{ \\voiceOne {voice(pattern['treble'], 'c')} }}"
        f" \\new Voice {{ \\voiceTwo {voice(pattern['bass'], 'c')} }} >> \\bar \"|.\" }}\n"
        "  \\layout { indent = 0 ragged-right = ##t line-width = 72\\mm }\n"
        "} }\n"
    )


def _midi_music(meta, segments, flats) -> str:
    """The voicings, as played, for listening back."""
    per_beat = 6 if meta.get("beat_unit") == 8 else 4
    bar16 = meta["beats_per_bar"] * per_beat
    pickup16 = meta.get("pickup_beats", 0) * per_beat
    pos, body = -pickup16, []
    for seg in segments:
        length16 = seg["beats"] * per_beat
        ev = chord_event(seg["shape"], flats)
        tokens = [ev + d for piece in _split_at_bars(pos, length16, bar16) for d in ly_durations(piece)]
        body.append(" ~ ".join(tokens))
        pos += length16
    partial = f"\\partial 16*{pickup16} " if pickup16 else ""
    time_sig, beat_dur = _time_sig(meta)
    return (f"\\time {time_sig} \\tempo {beat_dur} = {round(meta['bpm'])} {partial}"
            + " ".join(body))


def lily_source(res, with_tab=False) -> str:
    meta, segments, vocab, pattern = res["meta"], res["segments"], res["vocab"], res["pattern"]
    flats = meta["tonality"]["flats"]
    bpb = meta["beats_per_bar"]
    time_sig, beat_dur = _time_sig(meta)
    tonal = meta["tonality"]
    key_name = (LY_FLAT if flats else LY_SHARP)[tonal["tonic"]]
    mode = tonal["ly_mode"]
    bpm = round(meta["bpm"])
    title = meta["title"].replace('"', "'")

    common = [c for c in vocab if c["count"] > 1] or vocab
    once = [c for c in vocab if c["count"] == 1 and c not in common]
    rows = []
    for i in range(0, len(common), CELLS_PER_ROW):
        cells = " ".join(_chord_cell(c) for c in common[i:i + CELLS_PER_ROW])
        rows.append(f"\\markup \\fill-line {{ \\override #'(word-space . 0) \\line {{ {cells} }} }}")
    heard_once = ""
    if once:
        items = " \\hspace #2.5 ".join(
            f"\\concat {{ {chord_markup(c['chord'])} \\hspace #0.8 \\fontsize #-1.5 \"{_shape_text(c['shape'])}\" }}"
            for c in once
        )
        heard_once = (
            "\\markup \\vspace #0.6\n"
            f"\\markup \\override #'(line-width . 100) \\sans \\fontsize #-1.5 \\with-color {GREY} "
            f"\\wordwrap {{ \"Heard once, possibly noise:\" \\hspace #1 {items} }}\n"
        )

    pattern_part = ""
    if pattern:
        pattern_part = (
            "\\markup \\vspace #1.2\n"
            + _heading("Strumming pattern", f"The most common bar, {pattern['bars']} of them. "
                       "Stems up: fingers on the chord. Stems down: thumb on the bass.") + "\n"
            + _pattern_score(pattern, bpb, time_sig)
        )

    info = (
        f"\\line {{ \\sans \\fontsize #-0.5 {{ \\with-color {GREY} \"Key\" \"{meta['key']}\" "
        f"\\hspace #2 \\with-color {GREY} \"Meter\" \"{time_sig}{(' ' + meta['feel']) if meta.get('feel') in ('swing', 'shuffle') else ''}\" \\hspace #2 \\with-color {GREY} \"Tempo\" "
        f"\\concat {{ \\fontsize #-2 \\raise #0.6 \\note-by-number #2 #{1 if beat_dur == '4.' else 0} #UP \" = {bpm}\" }} }} }}"
    )
    return f"""\\version "2.24.0"
\\header {{
  title = "{title}"
  tagline = \\markup \\sans \\fontsize #-3 \\with-color {GREY} "Transcribed automatically by Leadsheet from a recording. Check it by ear."
}}
\\paper {{
  #(set-paper-size "a4")
  top-margin = 16\\mm
  bottom-margin = 14\\mm
  left-margin = 17\\mm
  right-margin = 17\\mm
  property-defaults.fonts.serif = "C059"
  property-defaults.fonts.sans = "Nimbus Sans"
  markup-markup-spacing = #'((basic-distance . 3) (padding . 0.8))
  markup-system-spacing = #'((basic-distance . 9) (padding . 2))
  score-markup-spacing = #'((basic-distance . 9) (padding . 2.5))
  system-system-spacing = #'((basic-distance . 15) (minimum-distance . 11) (padding . 2) (stretchability . 3))
  ragged-bottom = ##t
  ragged-last-bottom = ##t
  bookTitleMarkup = \\markup \\column {{
    \\fill-line {{ \\override #'(font-name . "C059 Bold") \\fontsize #7 \\fromproperty #'header:title }}
    \\vspace #0.6
    \\fill-line {{ {info} }}
    \\vspace #0.5
    \\override #'(span-factor . 1) \\override #'(thickness . 0.6) \\draw-hline
    \\vspace #0.8
  }}
  oddHeaderMarkup = \\markup \\fill-line {{
    \\unless \\on-first-page \\sans \\fontsize #-2 \\with-color {GREY} \\fromproperty #'header:title
    \\unless \\on-first-page \\sans \\fontsize #-2 \\with-color {GREY} \\fromproperty #'page:page-number-string
  }}
  evenHeaderMarkup = \\oddHeaderMarkup
}}
{_heading("Chords", "Low E string on the left")}
\\markup \\vspace #0.4
{chr(10).join(rows)}
{heard_once}{pattern_part}\\markup \\vspace #0.8
{_heading("Chart", "Grey chords were heard only once and may be wrong." if any(s.get("uncertain") for s in segments) else "")}
{_chart(meta, segments, key_name, mode)}
{_tab_part(res, key_name, mode) if with_tab else ""}\\score {{ \\new Staff {{ {_midi_music(meta, segments, flats)} }} \\midi {{ }} }}
"""


def _tab_part(res, key_name, mode) -> str:
    from . import tabrender
    meta = res["meta"]
    score = tabrender.lily_score(res.get("tab", []), res["beats"], res["beat_pos"], meta["beats_per_bar"],
                                 meta["tonality"]["flats"], key_name, mode, meta["bpm"])
    if not score:
        return ""
    return ("\\markup \\vspace #1.2\n"
            + _heading("Tablature", "Every note heard, on the string it most likely sounds on.") + "\n"
            + score)


def render_pdf(ly_text: str, out_dir: Path, stem: str = "leadsheet") -> Path:
    ly = out_dir / f"{stem}.ly"
    ly.write_text(ly_text)
    res = subprocess.run(["lilypond", "-s", "-o", str(out_dir / stem), str(ly)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-3000:])
    return out_dir / f"{stem}.pdf"


def tablature(res, bars_per_line=4):
    """Every note as plain-text tab, high E on top: one column per 16th (per 8th in
    compound meters)."""
    meta = res["meta"]
    subdiv = 3 if meta.get("beat_unit") == 8 else 4
    return tabrender.ascii_tab(res.get("tab", []), res["beats"], res["beat_pos"], meta["beats_per_bar"],
                               bars_per_line=bars_per_line, subdiv=subdiv)


def tablature_data(res):
    """The tab as data, for the app's engraved Tab view (`tab.json`)."""
    meta = res["meta"]
    subdiv = 3 if meta.get("beat_unit") == 8 else 4
    return tabrender.tab_data(res.get("tab", []), res["beats"], res["beat_pos"], meta["beats_per_bar"],
                              res.get("segments", []), subdiv=subdiv)


def markdown_summary(res) -> str:
    from . import tabrender
    meta, segments, vocab, pattern = res["meta"], res["segments"], res["vocab"], res["pattern"]
    time_sig, beat_dur = _time_sig(meta)
    unit = "dotted quarter" if beat_dur == "4." else "quarter note"
    lines = [f"# {meta['title']}", "",
             f"- **Key:** {meta['key']}",
             f"- **Tempo:** {meta['bpm']} BPM ({unit})",
             f"- **Meter:** {time_sig}" + (f" ({meta['feel']})" if meta.get("feel") in ("swing", "shuffle") else ""),
             f"- **Chord changes:** {len(segments)}", "",
             "## Chords used", "", "| Chord | Shape (low E → high E) | Times played |", "|---|---|---|"]
    for c in vocab:
        lines.append(f"| {c['chord']} | `{tab_text(c['shape'])}` | {c['count']} |")
    if pattern:
        def row(slots):
            return " ".join("x" if s else "." for s in slots)
        grid = "eighth" if pattern.get("subdiv") == 3 else "16th-note"
        lines += ["", f"## Right-hand pattern ({grid} grid, one bar)", "", "```",
                  "chord: " + row(pattern["treble"]), "bass:  " + row(pattern["bass"]), "```"]
    lines += ["", "## Timeline", "", "| Bar | Beat | Time | Chord | Shape |", "|---|---|---|---|---|"]
    for s in segments:
        name = s["chord"] + (" (?)" if s.get("uncertain") else "")
        lines.append(f"| {s['bar']} | {s.get('beat_in_bar', 1)} | {s['start']:.1f}s | {name} | `{tab_text(s['shape'])}` |")
    tab = tablature(res)
    if tab:
        unit = "eighth" if meta.get("beat_unit") == 8 else "16th"
        lines += ["", "## Tablature", "", f"One column per {unit} note; high E on top.", "", "```", tab, "```"]
    return "\n".join(lines) + "\n"
