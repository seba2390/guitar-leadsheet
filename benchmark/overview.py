"""OVERVIEW.md: the balance of the songs and the timeline of scores, as tables."""
from collections import Counter
from pathlib import Path

from . import scores as sc
from .catalog import GENRES, METER_CLASSES, PITCHES, TUNINGS

FILE = Path(__file__).resolve().with_name("OVERVIEW.md")
BANDS = ("under 70", "70-89", "90-109", "110-139", "140 and up")


def traits(songs):
    """What is counted: (heading, value of a song, the values in order)."""
    decades = sorted({s.decade for s in songs}, key=lambda d: (d == "not known", d != "before 1960", d))
    return [("Time signature", lambda s: s.meter_class, METER_CLASSES),
            ("Mode", lambda s: s.mode, ("major", "minor")),
            ("Tonic", lambda s: s.tonic, PITCHES),
            ("Tempo (BPM)", lambda s: s.tempo_band, BANDS),
            ("Tuning", lambda s: s.tuning, TUNINGS),
            ("Capo", lambda s: s.capo, ("no", "yes")),
            ("Released", lambda s: s.decade, decades)]


def _table(head, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)]


def text(songs, scores):
    everything, extra, songs = songs, [s for s in songs if s.part == "extra"], [s for s in songs if s.part == "even"]
    n = len(songs)
    held = sum(s.split == "heldout" for s in songs)
    checked = sum(s.traits == "file" for s in everything)
    out = ["# Benchmark overview", "", "Written by `python -m benchmark overview`; don't edit it by hand.", "",
           f"**{len(everything)} songs** by {len({s.artist for s in everything})} artists.",
           "", f"- **{n} spread evenly** over genres, time signatures, keys, tempos, tunings and decades: "
           f"{n - held} for tuning, {held} held out. The tables count these; their last column or row counts the rest.",
           f"- **{len(extra)} extra**, mostly 4/4 in standard tuning: {sum(s.split == 'tuning' for s in extra)} for "
           f"tuning, {sum(s.split == 'heldout' for s in extra)} held out. Scored apart from the even ones.",
           f"- The traits of {checked} are read from the song's own files; the other {len(everything) - checked} are estimates.",
           "", "## Genre and time signature", ""]
    cross = Counter((s.genre, s.meter_class) for s in songs)
    rows = [[name, *(cross[g, m] for m in METER_CLASSES), sum(cross[g, m] for m in METER_CLASSES)]
            for g, name in GENRES.items()]
    rows.append(["**All**", *(sum(cross[g, m] for g in GENRES) for m in METER_CLASSES), n])
    more = Counter(s.meter_class for s in extra)
    rows.append(["Extra", *(more[m] for m in METER_CLASSES), len(extra)])
    out += _table(["Genre", "4/4", "3/4", "6/8, 9/8, 12/8", "odd or changing", "All"], rows)
    for head, of, order in traits(everything)[1:]:
        c, x, h = Counter(map(of, songs)), Counter(map(of, extra)), Counter(of(s) for s in songs if s.split == "heldout")
        out += ["", f"## {head}", ""]
        out += _table([head, "Songs", "Share", "Held out", "Extra"],
                      [[v, c[v], f"{100 * c[v] / n:.0f}%", h[v], x[v]] for v in order])
    out += ["", "# Scores by version", "",
            "All in percent, higher is better. Scores of different sets can't be compared with each other."]
    versions = sorted({s.version for s in scores}, key=lambda v: [int(x) for x in v.split(".")])
    got = {(s.version, s.set, s.metric): s.value for s in scores}
    for k, name in sc.SETS.items():
        rows = [[label, *(f"{got[v, k, m]:g}" if (v, k, m) in got else "" for v in versions)]
                for m, label in sc.METRICS.items() if any((v, k, m) in got for v in versions)]
        if rows:
            out += ["", f"## {name}", ""] + _table(["", *versions], rows)
    return "\n".join(out) + "\n"
