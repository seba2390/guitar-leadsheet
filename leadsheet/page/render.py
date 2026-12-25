"""Write the lead sheet as LilyPond (-> PDF + MIDI) and a Markdown summary."""
import bisect
import math
import re
import subprocess
from pathlib import Path

from ..guitar.tuning import STANDARD
from ..harmony import symbols, spelling
from . import tabrender


def terse(shape):
    """LilyPond fret-diagram-terse string, low E first: 'x;5;3;3;3;x;'."""
    return "".join(("x" if f is None else ("o" if f == 0 else str(f))) + ";" for f in shape)


def tab_text(shape):
    """Human-readable 'x-5-3-3-3-x' (low E -> high E)."""
    return "-".join("x" if f is None else str(f) for f in shape)


def _note(midi, key, chord=None):
    return spelling.ly_pitch(midi, spelling.note_fifths(midi % 12, key, chord))


def _key(meta):
    return spelling.key_fifths(meta["tonality"]["scale_major"])


def _chord(seg):
    """What spelling needs to know of a chord: root, quality, intervals."""
    return seg["root"], seg["quality"], symbols.intervals(seg["quality"])


def _subdiv(meta):
    return 3 if meta.get("beat_unit") == 8 else 4


def chord_event(seg, key, strings=STANDARD):
    notes = [f"{_note(strings[s] + f, key, _chord(seg))}\\{6 - s}"
             for s, f in enumerate(seg["shape"]) if f is not None]
    return "<" + " ".join(notes) + ">"


# Titles and text in a book face, chord symbols and fret numbers in a plain one.
# The first of each that is installed is used; the last come with LilyPond.
FONTS = {"serif": "Baskerville, Libre Baskerville, TeX Gyre Schola",
         "sans": "Avenir Next, Nunito Sans, TeX Gyre Heros"}
CHORD_FONT = "\\override #'(font-series . semibold) \\sans"
CELLS_PER_ROW = 8
MOST_CHORDS = 12  # in the overview: a jazz tune can have thirty
BARS_PER_LINE = 4


def _accidental(acc: str) -> str:
    glyph = "\\flat" if acc == "b" else "\\sharp"
    return f"\\raise #0.5 \\fontsize #-3 {glyph}"


def _extension(text: str) -> str:
    """'7(b13)' -> concat of text and flat/sharp glyphs."""
    parts = []
    for piece in re.split(r"([b#])(?=\d)", text):
        if piece in ("b", "#"):
            parts.append("\\hspace #0.25 " + _accidental(piece) + " \\hspace #0.25")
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
        parts.append("\\hspace #0.15 \\raise #0.75 \\fontsize #-2.5 " + _extension(rest))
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
    "\\override #'(size . 1.15) "
    "\\override #'(fret-diagram-details . ((finger-code . none) (dot-radius . 0.34) "
    "(top-fret-thickness . 4) (string-thickness-factor . 0) (xo-font-magnification . 0.4) "
    "(xo-padding . 0.25) (fret-label-font-mag . 0.45) (label-dir . 1) (fret-label-horizontal-offset . 0.7) (number-type . custom) "
    "(fret-label-custom-format . \"~a fr\") (fret-count . 4)))"
)


def _chord_cell(c) -> str:
    return (
        "\\hcenter-in #13 \\center-column { "
        f"{CHORD_FONT} \\fontsize #0.5 {chord_markup(c['chord'])} \\vspace #0.3 "
        f"\\sans {FRET_DETAILS} \\fret-diagram-terse \"{terse(c['shape'])}\" }}"
    )


def _print_text(text: str) -> str:
    """Safe inside a LilyPond string, with a printer's apostrophe."""
    return text.replace("\\", "").replace('"', "\u201d").replace("'", "\u2019")


def _fact(name, value) -> str:
    return (f"\\hcenter-in #25 \\override #'(baseline-skip . 2.6) "
            f"\\center-column {{ \\italic \\fontsize #-1.5 \"{name}\" {value} }}")


def _tuning_text(meta) -> str:
    """'Standard (E A D G B E)', 'Drop D (D A D G B E), capo 2'."""
    letters = meta.get("tuning", "E A D G B E")
    name = meta.get("tuning_name", "Standard")
    return (letters if name == letters else f"{name} ({letters})") + (f", capo {meta['capo']}" if meta.get("capo") else "")


def _tuning_markup(meta) -> str:
    parts = re.split(r"(?<=[A-G])([b#])", _tuning_text(meta))
    return "\\concat { " + " ".join(_accidental(p) if p in ("b", "#") else f'"{p}"' for p in parts if p) + " }"


def _key_markup(name: str) -> str:
    """'Db Ionian (major)' -> D-flat major; other modes keep their name."""
    tonic, _, mode = name.partition(" ")
    plain = re.search(r"\((?:natural )?(major|minor)\)", mode)
    return f"\\concat {{ {chord_markup(tonic)} \" {plain.group(1) if plain else mode}\" }}"


def _time_sig(meta):
    """('6/8', '4.') for compound meters, ('4/4', '4') otherwise."""
    bpb = meta["beats_per_bar"]
    if meta.get("beat_unit") == 8:
        return f"{bpb * 3}/8", "4."
    return f"{bpb}/4", "4"


def _in_brackets(mark):
    return f"\\concat {{ \"(\" {mark} \")\" }}"


def _symbol(mark, size):
    """A chord symbol to print over the music; all take the same height, so that
    they stand on one line."""
    return f"\\with-dimension #Y #'(0 . 2.2) {CHORD_FONT} \\fontsize #{size} {mark}"


def _spans(meta, segments):
    """The song beat by beat from the first bar: [(segment or None, beats)], None
    where no chord sounds, so that every chord stays on its own beat."""
    pos = meta["bar1_beat"] - meta["pickup_beats"]
    out = []
    for seg in segments:
        if seg["b0"] > pos:
            out.append((None, seg["b0"] - pos))
        out.append((seg, seg["beats"]))
        pos = seg["b0"] + seg["beats"]
    return out


def _clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _chart(res, key_name, mode) -> str:
    """Slash notation, one slash per beat, the chord symbol where it changes, and
    where in the recording each line starts."""
    meta = res["meta"]
    bpb, pickup = meta["beats_per_bar"], meta["pickup_beats"]
    time_sig, beat_dur = _time_sig(meta)
    beats = []  # (name markup or None, uncertain, a chord sounds)
    last = None
    for seg, n in _spans(meta, res["segments"]):
        name = seg["chord"] if seg else "N.C."
        mark = None
        if seg and name != last:  # another voicing of the same chord needs no new symbol
            mark = chord_markup(name)
        elif not seg and n >= bpb:  # a short gap is just a rest
            mark = '"N.C."'
        beats.append((mark, bool(seg and seg.get("uncertain")), seg is not None))
        beats.extend([(None, False, seg is not None)] * (n - 1))
        last = name
    while (len(beats) - pickup) % bpb:  # fill the last bar
        beats.append((None, False, beats[-1][2] if beats else False))
    tokens, bar_count = [], 0
    current, line_start = None, True
    for i, (mark, unsure, sounds) in enumerate(beats):
        tok = "b'" + beat_dur + ("" if sounds else "\\rest")
        if mark:
            current = _in_brackets(mark) if unsure else mark
        if mark or line_start and current:  # every line starts with its chord
            tok += f"^\\markup {_symbol(current, 1.5)}"
        line_start = False
        tokens.append(tok)
        pos = i + 1 - pickup
        if pos > 0 and pos % bpb == 0:
            bar_count += 1
            tokens.append("|")
            if bar_count % BARS_PER_LINE == 0 and i + 1 < len(beats):
                tokens.append("\\break")
                line_start = True
    # a short last line keeps the bar width of the others
    missing = -bar_count % BARS_PER_LINE if bar_count > BARS_PER_LINE else 0
    fill = f" \\stopStaff \\hide Staff.BarLine {f's{beat_dur}*{bpb} ' * missing}" if missing else ""
    partial = f"\\partial {beat_dur}*{pickup} " if pickup else ""
    # nothing heard: a bar's rest, as LilyPond prints no page for an empty score
    lines = " ".join(tokens) or f"R1*{time_sig}"
    return (
        "\\score {\n"
        "  \\new Staff {\n"
        f"    \\clef treble \\key {key_name} \\{mode} \\time {time_sig} {partial}\n"
        "    \\improvisationOn \\omit Stem\n"
        f"    {lines}\n"
        f"    \\bar \"|.\"{fill}\n"
        "  }\n"
        "  \\layout {\n"
        "    indent = 0\n"
        "    \\context { \\Score\n"
        "      \\override NonMusicalPaperColumn.line-break-permission = ##f\n"
        "      \\override BarNumber.break-visibility = ##(#f #f #t)\n"
        "      \\override BarNumber.font-size = #-2.5\n"
        "      \\override BarNumber.font-shape = #'italic\n"
        "      \\override SpacingSpanner.uniform-stretching = ##t\n"
        "      \\override TextScript.staff-padding = #1.6\n"
        "      \\override MetronomeMark.padding = #1.4\n"
        "      \\override TextScript.self-alignment-X = #LEFT\n"
        "    }\n"
        "  }\n"
        "}\n"
    )


def _pattern_score(pattern, bpb, time_sig=None) -> str:
    subdiv = pattern.get("subdiv", 4)
    time_sig = time_sig or f"{bpb}/4"

    def voice(slots, pitch):
        """Each hit lasts until the next one: readable rhythm instead of 16th rests."""
        n = len(slots)
        hits = [i for i, s in enumerate(slots) if s]
        out = [f"r{d}" for _, d in tabrender.values(0, hits[0] if hits else n, n, subdiv)]
        for a, b in zip(hits, hits[1:] + [n]):
            out.append(" ~ ".join(f"{pitch}{d}" for _, d in tabrender.values(a, b - a, n, subdiv)))
        return " ".join(out)

    music = voice([t or b for t, b in zip(pattern["treble"], pattern["bass"])], "c")
    return (
        "\\score {\n"
        f"  \\new RhythmicStaff {{ \\time {time_sig} \\improvisationOn {music} \\bar \"|.\" }}\n"
        "  \\layout { indent = 0 ragged-right = ##t line-width = 80\\mm #(layout-set-staff-size 16) }\n"
        "}"
    )


def _midi_music(meta, segments, key) -> str:
    """The voicings, as played, for listening back."""
    subdiv = _subdiv(meta)
    bar = meta["beats_per_bar"] * subdiv
    pickup = meta["pickup_beats"] * subdiv
    pos, body = bar - pickup if pickup else 0, []
    for seg, n in _spans(meta, segments):
        vals = tabrender.values(pos, n * subdiv, bar, subdiv)
        ev = chord_event(seg, key, meta.get("open", STANDARD)) if seg else "r"
        body.append((" ~ " if seg else " ").join(ev + d for _, d in vals))
        pos += n * subdiv
    partial = f"\\partial {8 if subdiv == 3 else 16}*{pickup} " if pickup else ""
    time_sig, beat_dur = _time_sig(meta)
    return (f"\\time {time_sig} \\tempo {beat_dur} = {round(meta['bpm'])} {partial}"
            + " ".join(body))


def lily_source(res, with_tab=True) -> str:
    meta, segments, vocab, pattern = res["meta"], res["segments"], res["vocab"], res["pattern"]
    key = _key(meta)
    bpb = meta["beats_per_bar"]
    time_sig, beat_dur = _time_sig(meta)
    tonal = meta["tonality"]
    key_name = spelling.ly_name(spelling.note_fifths(tonal["tonic"], key))
    mode = tonal["ly_mode"]
    bpm = round(meta["bpm"])
    title = _print_text(meta["title"])
    title_size = min(7.0, max(7 + 6 * math.log2(32 / max(len(title), 1)), 1.0))  # a long one still fits

    common = [c for c in vocab if c["count"] > 1] or vocab
    common = common[:MOST_CHORDS]  # the most played come first
    per_row = math.ceil(len(common) / max(math.ceil(len(common) / CELLS_PER_ROW), 1)) or 1  # rows of even length
    rows = []
    for i in range(0, len(common), per_row):
        cells = " ".join(_chord_cell(c) for c in common[i:i + per_row])
        rows.append(f"\\markup \\fill-line {{ \\override #'(word-space . 0) \\line {{ {cells} }} }}\n\\markup \\vspace #0.4")

    pattern_part = ""
    if pattern:
        pattern_part = (
            "\\markup \\fill-line { \\line { \\raise #-0.6 \\italic \"Strumming pattern\" \\hspace #2 "
            + _pattern_score(pattern, bpb, time_sig) + " } }\n\\markup \\vspace #0.5\n"
        )
    score = _score_part(res, key_name, mode) if with_tab else ""
    note = "Transcribed by Leadsheet from the recording."
    if any(s.get("uncertain") for s in segments):
        note += " Chords in parentheses were heard only once."
    artist = _print_text(meta.get("artist") or "")
    artist_line = f"\\fill-line {{ \\fontsize #1.5 \"{artist}\" }} \\vspace #0.5" if artist else ""
    feel = {"swing": "Swing", "shuffle": "Shuffle"}.get(meta.get("feel"), f"Triplet ({time_sig})" if beat_dur == "4." else "Straight")
    facts = " ".join(_fact(name, value) for name, value in (
        ("Tuning", _tuning_markup(meta)), ("Key", _key_markup(meta["key"])), ("Feel", f'"{feel}"'),
        ("Tempo", f"\\concat {{ \\fontsize #-2.5 \\note {{ {beat_dur} }} #UP \" = {bpm} BPM\" }}")))
    return f"""\\version "2.24.0"
\\header {{
  title = "{title}"
  tagline = \\markup \\italic \\fontsize #-2 "{note}"
}}
\\paper {{
  #(set-paper-size "a4")
  top-margin = 16\\mm
  bottom-margin = 14\\mm
  left-margin = 17\\mm
  right-margin = 17\\mm
  property-defaults.fonts.serif = "{FONTS['serif']}"
  property-defaults.fonts.sans = "{FONTS['sans']}"
  markup-markup-spacing = #'((basic-distance . 3) (padding . 0.8))
  markup-system-spacing = #'((basic-distance . 9) (padding . 2))
  score-markup-spacing = #'((basic-distance . 9) (padding . 2.5))
  system-system-spacing = #'((basic-distance . 13) (minimum-distance . 10) (padding . 2) (stretchability . 3))
  page-breaking = #ly:minimal-breaking
  ragged-bottom = ##t
  ragged-last-bottom = ##t
  bookTitleMarkup = \\markup \\column {{
    \\fill-line {{ \\bold \\fontsize #{title_size:.1f} \\fromproperty #'header:title }}
    \\vspace #0.7
    {artist_line}
    \\override #'(thickness . 0.8) \\draw-hline
    \\vspace #0.2
    \\fill-line {{ \\override #'(word-space . 0) \\line {{ {facts} }} }}
    \\vspace #0.5
    \\override #'(thickness . 0.8) \\draw-hline
    \\vspace #0.6
  }}
  oddHeaderMarkup = \\markup \\fill-line {{
    \\unless \\on-first-page \\italic \\fontsize #-1 \\fromproperty #'header:title
    \\unless \\on-first-page \\fontsize #-1 \\fromproperty #'page:page-number-string
  }}
  evenHeaderMarkup = \\oddHeaderMarkup
}}
{chr(10).join(rows)}
{pattern_part}{score or _chart(res, key_name, mode)}
\\score {{ \\new Staff {{ {_midi_music(meta, segments, key)} }} \\midi {{ }} }}
"""


def _tab_grid(res):
    """The tab on the sheet's own bars: (slots, n_slots, subdiv, chords as [(slot, segment)])."""
    meta = res["meta"]
    bpb, subdiv = meta["beats_per_bar"], _subdiv(meta)
    first = meta["bar1_beat"] - (bpb if meta["pickup_beats"] else 0)
    slots, n_slots, _ = tabrender.grid(res.get("tab", []), res["beats"], res["beat_pos"], bpb, subdiv,
                                       first=first, swing=meta.get("feel") in ("swing", "shuffle"))
    chords, last = [], None
    for seg in res.get("segments", []):
        if seg["chord"] != last:
            chords.append(((seg["b0"] - first) * subdiv, seg))
        last = seg["chord"]
    return slots, n_slots, subdiv, chords


def _score_part(res, key_name, mode) -> str:
    meta = res["meta"]
    slots, n_slots, subdiv, chords = _tab_grid(res)
    if not slots:
        return ""
    # the chords may go on after the guitar's last note
    bar = meta["beats_per_bar"] * subdiv
    first = meta["bar1_beat"] - (meta["beats_per_bar"] if meta["pickup_beats"] else 0)
    spans = [((s["b0"] - first) * subdiv, (s["b0"] + s["beats"] - first) * subdiv) for s in res["segments"]]
    n_slots = max(n_slots, -(-max((b for _, b in spans), default=0) // bar) * bar)
    chord_bars = {k for a, b in spans for k in range(max(a, 0) // bar, -(-b // bar))}
    starts = [s for s, _ in chords]

    def chord_at(slot):
        k = bisect.bisect_right(starts, slot) - 1
        return _chord(chords[k][1]) if k >= 0 else None

    return tabrender.lily_score(
        slots, n_slots, meta["beats_per_bar"], _key(meta), f"{key_name} \\{mode}", _time_sig(meta)[0], subdiv,
        meta["pickup_beats"], [(s, _symbol(_in_brackets(chord_markup(c["chord"])) if c.get("uncertain")
                                           else chord_markup(c["chord"]), 1)) for s, c in chords],
        chord_at, chord_bars, meta.get("open", STANDARD))


def render_pdf(ly_text: str, out_dir: Path, stem: str = "leadsheet") -> Path:
    ly = out_dir / f"{stem}.ly"
    ly.write_text(ly_text)
    res = subprocess.run(["lilypond", "-s", "-o", str(out_dir / stem), str(ly)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-3000:])
    pdf = out_dir / f"{stem}.pdf"
    if not pdf.exists():
        raise RuntimeError(f"LilyPond wrote no PDF. {res.stderr[-3000:]}")
    return pdf


def _tab_text_args(res):
    slots, n_slots, subdiv, chords = _tab_grid(res)
    return dict(slots=slots, n_slots=n_slots, bpb=res["meta"]["beats_per_bar"], subdiv=subdiv,
                chords=[(s, c["chord"]) for s, c in chords],
                first_bar=0 if res["meta"]["pickup_beats"] else 1)


def tablature(res, bars_per_line=4):
    """Every note as plain-text tab, high E on top: one column per 16th (per 8th in
    compound meters)."""
    return tabrender.ascii_tab(**_tab_text_args(res), per_line=bars_per_line)


def tablature_data(res):
    """The tab as data, for the app's engraved Tab view (`tab.json`)."""
    return tabrender.tab_data(**_tab_text_args(res))


def markdown_summary(res) -> str:
    meta, segments, vocab, pattern = res["meta"], res["segments"], res["vocab"], res["pattern"]
    time_sig, beat_dur = _time_sig(meta)
    unit = "dotted quarter" if beat_dur == "4." else "quarter note"
    lines = [f"# {meta['title']}", "",
             f"- **Key:** {meta['key']}",
             f"- **Tuning:** {_tuning_text(meta)}",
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
