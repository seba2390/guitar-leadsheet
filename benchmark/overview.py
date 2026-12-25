"""OVERVIEW.md: the balance of the songs and the timeline of scores, as tables. And <split>/data_statistics.md: what the
songs of train, validation and test are like."""
from collections import Counter
from pathlib import Path

from . import scores as sc
from .catalog import GENRES, METER_CLASSES, METERS, PITCHES, SPLITS, TUNINGS

FILE = Path(__file__).resolve().with_name("OVERVIEW.md")
PROGRESS = FILE.with_name("progress.svg")
# the scores a player would ask about
SHOWN = {"meter": "Time signature", "tempo": "Tempo", "majmin": "Chords", "key": "Key", "tuning": "Tuning and capo", "notes_f": "Guitar notes",
         "fret": "String and fret", "voicing": "Exact chord shape"}
ABOUT = {"train": "The models learn from these songs.",
         "validation": "These songs choose between versions, settings and models. No model learns from them.",
         "test": "These songs say how good a release is. They are scored for a release only and never guide anything."}
BANDS = ("under 70", "70-89", "90-109", "110-139", "140 and up")
OLD = 91  # how many songs the scores up to 0.1.7 are the means of; most of them failed the checklist since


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


def _crossed(songs):
    """genre by time signature"""
    cross = Counter((s.genre, s.meter_class) for s in songs)
    rows = [[name, *(cross[g, m] for m in METER_CLASSES), sum(cross[g, m] for m in METER_CLASSES)] for g, name in GENRES.items()]
    rows.append(["**All**", *(sum(cross[g, m] for g in GENRES) for m in METER_CLASSES), len(songs)])
    return _table(["Genre", "4/4", "3/4", "6/8, 9/8, 12/8", "odd or changing", "All"], rows)


def text(songs, scores):
    n = len(songs)
    out = ["# Benchmark overview", "", "Written by `python -m benchmark overview`; don't edit it by hand.", "",
           f"**{n} songs** by {len({s.artist for s in songs})} artists: {', '.join(f'{sum(s.split == k for s in songs)} {k}' for k in SPLITS)}. "
           "What they are like is read from their tabs.", "", "## Genre and time signature", "", *_crossed(songs)]
    for head, of, order in traits(songs)[1:]:
        c, each = Counter(map(of, songs)), [Counter(of(s) for s in songs if s.split == k) for k in SPLITS]
        out += ["", f"## {head}", ""]
        out += _table([head, "Songs", "Share", *(k.capitalize() for k in SPLITS)],
                      [[v, c[v], f"{100 * c[v] / max(n, 1):.0f}%", *(x[v] for x in each)] for v in order])
    versions = by_age(scores)
    got = {(s.version, s.metric): s.value for s in scores}
    out += ["", "# Scores by version", "", f"![Scores by version]({PROGRESS.name})", "",
            f"In percent, higher is better, on the same {OLD} train and validation songs up to 0.1.7, which are no longer all in the benchmark, and on the {len(sc.songs())} of progress.txt after it. A version that isn't here "
            "scores as the one before it.", ""]
    out += _table(["", *versions], [[label, *(f"{got[v, m]:g}" if (v, m) in got else "" for v in versions)]
                                    for m, label in sc.METRICS.items() if any((v, m) in got for v in versions)])
    return "\n".join(out) + "\n"


def by_age(scores):
    return sorted({s.version for s in scores}, key=lambda v: [int(x) for x in v.split(".")])


def progress(scores):
    """progress.svg: a small chart for each of SHOWN, from the oldest version to the newest."""
    versions, got = by_age(scores), {(s.version, s.metric): s.value for s in scores}
    wide, high, columns, edge, plot = 212, 164, 4, 16, 64
    rows = -(-len(SHOWN) // columns)
    width, height = 2 * edge + columns * wide, 2 * edge + 30 + rows * high
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
           'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
           f"<title>Scores of Leadsheet {versions[0]} to {versions[-1]}, in percent</title>",
           f'<rect width="{width}" height="{height}" rx="12" fill="#ffffff"/>',
           f'<text x="{edge + 12}" y="{edge + 14}" font-size="13" fill="#666666">Percent right, up to 0.1.7 on the same {OLD} songs (chord shape: those in standard tuning)</text>']
    for i, (metric, name) in enumerate(SHOWN.items()):
        x0, y0 = edge + i % columns * wide + 12, edge + 30 + i // columns * high
        points = [(k, got[v, metric]) for k, v in enumerate(versions) if (v, metric) in got]
        at = lambda k, value: (x0 + 14 + k * (wide - 58) / max(len(versions) - 1, 1), y0 + 58 + plot * (1 - value / 100))
        dots, base = [at(*p) for p in points], y0 + 58 + plot
        out += [f'<text x="{x0}" y="{y0 + 20}" font-size="13" font-weight="600" fill="#191919">{name}</text>',
                f'<line x1="{x0}" y1="{base}" x2="{x0 + wide - 28}" y2="{base}" stroke="#d9d9d9"/>',
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in dots)}" fill="none" stroke="#257de0" stroke-width="2" '
                'stroke-linejoin="round" stroke-linecap="round"/>']
        for j, ((k, value), (x, y)) in enumerate(zip(points, dots)):
            last = j == len(points) - 1
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#257de0" stroke="#ffffff" stroke-width="2"/>')
            if last or not j:
                out.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" font-size="{15 if last else 12}" font-weight="{600 if last else 400}" '
                           f'fill="{"#191919" if last else "#666666"}" text-anchor="middle">{value:.0f}</text>')
            if last or not j or len(versions) <= 4:
                out.append(f'<text x="{x:.1f}" y="{base + 16}" font-size="11" fill="#666666" text-anchor="middle">{versions[k]}</text>')
    return "\n".join([*out, "</svg>"]) + "\n"


def statistics_file(split):
    return FILE.parent / split / "data_statistics.md"


def statistics(split, songs):
    """data_statistics.md of a split."""
    songs = [s for s in songs if s.split == split]
    out = [f"# Data statistics: {split}", "", "Written by `python -m benchmark overview`; don't edit it by hand.", "",
           f"{ABOUT[split]} [The benchmark's README](../README.md) explains the splits.", "",
           f"**{len(songs)} songs** by {len({s.artist for s in songs})} artists. What they are like is read from their tabs."]

    def counted(head, of, order, names=None):
        c = Counter(map(of, songs))
        out.extend(["", f"## {head}", ""] + _table([head, "Songs", "Share"], [
            [(names or {}).get(v, v), c[v], f"{100 * c[v] / len(songs):.0f}%" if songs else ""] for v in order]))

    guitar = lambda s: ("standard tuning" if s.tuning == "standard" else "another tuning") + (", capo" if s.capo == "yes" else ", no capo")
    counted("Genre", lambda s: s.genre, GENRES, GENRES)
    counted("Time signature", lambda s: s.meter, METERS, {"mixed": "changes within the song"})
    counted("Key", lambda s: f"{s.tonic} {s.mode}", [f"{p} {m}" for m in ("major", "minor") for p in PITCHES])
    for head, of, order in traits(songs):
        if head not in ("Time signature", "Tonic"):
            counted(head, of, order)
    counted("Tuning and capo", guitar, [f"{t}, {c}" for t in ("standard tuning", "another tuning") for c in ("no capo", "capo")])
    counted("Can't be scored", lambda s: s.unscored, ("", "key", "chords", "key chords"),
            {"": "nothing: all of it can", "key chords": "key and chords"})
    out += ["", "## Genre and time signature", "", *_crossed(songs)]
    return "\n".join(out) + "\n"


def write(songs, scores):
    """Write all of them; returns the files."""
    texts = {FILE: text(songs, scores), PROGRESS: progress(scores), **{statistics_file(k): statistics(k, songs) for k in SPLITS}}
    for file, content in texts.items():
        file.parent.mkdir(exist_ok=True)
        file.write_text(content, encoding="utf-8")
    return list(texts)
