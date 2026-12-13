"""Write the lead sheet as LilyPond (-> PDF + MIDI) and a Markdown summary."""
import subprocess
from pathlib import Path

from .voicing import TUNING, tab_text, terse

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


def lily_source(meta, segments, vocab, pattern, flats) -> str:
    bpb = meta["beats_per_bar"]
    bar16 = bpb * 4
    tonal = meta["tonality"]
    key_name = (LY_FLAT if flats else LY_SHARP)[tonal["tonic"]]
    mode = tonal["ly_mode"]

    seen = set()
    body = []
    pickup16 = meta["pickup_beats"] * 4
    pos = -pickup16
    for seg in segments:
        length16 = seg["beats"] * 4
        # Python's modulo makes negative (pickup) positions split correctly too
        pieces = _split_at_bars(pos, length16, bar16)
        ev = chord_event(seg["shape"], flats)
        name = seg["chord"].replace('"', "") + (" (?)" if seg.get("uncertain") else "")
        mark = f'^\\markup {{ \\bold "{name}" }}'
        if name not in seen:
            seen.add(name)
            mark = (f'^\\markup {{ \\center-column {{ \\bold "{name}" '
                    f'\\fret-diagram-terse "{terse(seg["shape"])}" }} }}')
        tokens = []
        for i, piece in enumerate(pieces):
            for j, d in enumerate(ly_durations(piece)):
                tokens.append(ev + d + (mark if not tokens else ""))
        body.append(" ~ ".join(tokens))
        pos += length16

    partial = f"\\partial 16*{pickup16}" if pickup16 else ""
    music = (f'\\clef "treble_8" \\key {key_name} \\{mode} \\time {bpb}/4 '
             f'\\tempo 4 = {round(meta["bpm"])} {partial}\n  ' + "\n  ".join(body) + ' \\bar "|."')

    # chord vocabulary chart: one diagram per distinct chord name
    cells = [
        f'\\center-column {{ \\bold "{c["chord"]}{" (?)" if c["count"] == 1 else ""}" '
        f'\\fret-diagram-terse "{terse(c["shape"])}" '
        f'\\small "{tab_text(c["shape"])}" }}'
        for c in vocab
    ]
    rows = ["\\markup \\fill-line { " + " ".join(cells[i:i + 6]) + " }" for i in range(0, len(cells), 6)]

    def voice(slots, pitch):
        """Each hit lasts until the next one: readable rhythm instead of 16th rests."""
        hits = [i for i, s in enumerate(slots) if s]
        if not hits:
            return " ".join(f"r{d}" for d in ly_durations(len(slots)))
        out = [f"r{d}" for d in ly_durations(hits[0])]
        for a, b in zip(hits, hits[1:] + [len(slots)]):
            durs = ly_durations(b - a)
            out.append(" ~ ".join(f"{pitch}{d}" for d in durs))
        return " ".join(out)

    pat = ""
    if pattern:
        pat = (
            f"\\markup \\bold \"Right-hand pattern — most common bar of {pattern['bars']} "
            "(top line: fingers / chord, bottom line: thumb / bass)\"\n"
            "\\score { << "
            f"\\new RhythmicStaff {{ \\time {bpb}/4 {voice(pattern['treble'], 'c')} }} "
            f"\\new RhythmicStaff {{ {voice(pattern['bass'], 'c')} }} >> \\layout {{ indent = 0 }} }}"
        )

    return f"""\\version "2.24.0"
\\header {{
  title = "{meta['title']}"
  subtitle = "Tonality: {meta['key']}  ·  ♩ = {round(meta['bpm'])}  ·  {bpb}/4"
  subsubtitle = "Scale/key signature as detected by madmom: {tonal['madmom_key']}"
  tagline = "Auto-transcribed with guitar-leadsheet — check by ear"
}}
\\paper {{ #(set-paper-size "a4") }}
\\markup \\bold "Chords used (as detected; low E → high E)"
{chr(10).join(rows)}
\\markup \\vspace #1
{pat}
music = {{ {music} }}
\\score {{
  <<
    \\new Staff \\with {{ instrumentName = "Gtr" \\override StringNumber.stencil = ##f }} \\music
    \\new TabStaff \\with {{ \\override TextScript.stencil = ##f }} \\music
  >>
  \\layout {{ }}
}}
\\score {{ \\unfoldRepeats \\new Staff \\music \\midi {{ }} }}
"""


def render_pdf(ly_text: str, out_dir: Path, stem: str = "leadsheet") -> Path:
    ly = out_dir / f"{stem}.ly"
    ly.write_text(ly_text)
    res = subprocess.run(["lilypond", "-s", "-o", str(out_dir / stem), str(ly)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-3000:])
    return out_dir / f"{stem}.pdf"


def markdown_summary(meta, segments, vocab, pattern) -> str:
    lines = [f"# {meta['title']}", "",
             f"- **Key:** {meta['key']}",
             f"- **Tempo:** {meta['bpm']} BPM (quarter note), {meta['beats_per_bar']}/4",
             f"- **Chord changes:** {len(segments)}", "",
             "## Chords used", "", "| Chord | Shape (low E → high E) | Times played |", "|---|---|---|"]
    for c in vocab:
        lines.append(f"| {c['chord']} | `{tab_text(c['shape'])}` | {c['count']} |")
    if pattern:
        def row(slots):
            return " ".join("x" if s else "." for s in slots)
        lines += ["", "## Right-hand pattern (16th-note grid, one bar)", "", "```",
                  "chord: " + row(pattern["treble"]), "bass:  " + row(pattern["bass"]), "```"]
    lines += ["", "## Timeline", "", "| Bar | Time | Chord | Shape | madmom |", "|---|---|---|---|---|"]
    for s in segments:
        name = s["chord"] + (" (?)" if s.get("uncertain") else "")
        lines.append(f"| {s['bar']} | {s['start']:.1f}s | {name} | `{tab_text(s['shape'])}` | {s['coarse']} |")
    return "\n".join(lines) + "\n"
