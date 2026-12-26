"""OVERVIEW.md: the balance of the songs and the timeline of scores, as tables. And <split>/data_statistics.md: what the
songs of train, validation and test are like."""
from collections import Counter
from pathlib import Path

from . import scores as sc
from .catalog import GENRES, METER_CLASSES, METERS, PITCHES, SPLITS, TUNINGS

FILE = Path(__file__).resolve().with_name("OVERVIEW.md")
PROGRESS = FILE.with_name("progress.svg")
# the scores a player would ask about
SHOWN = {"meter": "Time signature", "tempo": "Tempo", "majmin": "Chords", "key": "Key",
         "tuning": "Sounding tuning", "capo": "Capo", "notes_f": "Guitar notes", "fret": "String and fret",
         "shape": "Exact chord shape", "voicing": "Shape (standard only)"}
CONTROL, RERUN = "0.1.3-control", "0.1.7-rerun"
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
    cut = versions.index(CONTROL)
    out += ["", "# Scores by version", "", f"![Scores by version]({PROGRESS.name})", "",
            f"Percent right on the same {len(sc.songs())} train and validation songs in `progress.txt`. "
            "Not every song qualifies for every measure. The 0.1.3 control turns off the old song-trained tempo chooser. "
            "It has enough matched notes to score string and fret on 34 songs, versus 36 for 0.1.7 and 0.1.8. "
            "The 0.1.7 rerun used the new checklist for scoring, "
            "but its models learned from material that later failed. These are development scores, not release tests.", ""]

    def history(group):
        return _table(["", *group], [[label, *(f"{got[v, m]:g}" if (v, m) in got else "" for v in group)]
                                     for m, label in sc.METRICS.items() if any((v, m) in got for v in group)])

    out += history(versions[cut:])
    out += ["", "## Earlier benchmark", "", f"These scores used {OLD} songs, most of which later failed the checklist. "
            "Do not compare them with the chart above.", "", *history(versions[:cut])]
    return "\n".join(out) + "\n"


def by_age(scores):
    def order(v):
        number = tuple(map(int, v.split("-")[0].split(".")))
        historical = number <= (0, 1, 7) and v not in (CONTROL, RERUN)
        return not historical, number

    return sorted({s.version for s in scores}, key=order)


def progress(scores):
    """Compare only versions scored on the fixed roster. Never connect the old and new benchmarks."""
    versions, got = by_age(scores), {(s.version, s.metric): s.value for s in scores}
    latest = versions[-1]
    label = latest.replace("-candidate", " candidate")
    width, height = 900, 128 + 36 * len(SHOWN)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
           'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="15" fill="#20352c">',
           f"<title>Leadsheet: 0.1.3 control, 0.1.7 rerun and {label}, percent right</title>",
           f'<rect width="{width}" height="{height}" rx="12" fill="#ffffff"/>',
           f'<text x="24" y="32" font-size="18" font-weight="600">Same {len(sc.songs())} songs · Train and validation</text>',
           '<text x="24" y="64" fill="#586760">Percent right</text>',
           '<text x="876" y="32" text-anchor="end" font-size="14" fill="#586760">Change since 0.1.7</text>',
           '<g text-anchor="end" font-size="14" font-weight="600">',
           '<text x="566" y="64" fill="#445893">0.1.3 control</text>',
           '<text x="662" y="64" fill="#586760">0.1.7 rerun</text>',
           f'<text x="792" y="64">{label}</text>',
           '<text x="876" y="64">Change</text></g>']
    for tick in (0, 25, 50, 75, 100):
        x = 210 + 2.4 * tick
        out += [f'<text x="{x}" y="64" font-size="12" text-anchor="middle" fill="#586760">{tick}</text>',
                f'<path d="M{x} 76V{height - 46}" stroke="#e8eeeb"/>']
    for i, (metric, name) in enumerate(SHOWN.items()):
        first, old, new = (got[v, metric] for v in (CONTROL, RERUN, latest))
        y = 96 + 36 * i
        color = "#157052" if new > old else "#a04423" if new < old else "#586760"
        change = f"{new - old:+.1f} pt" if new != old else "—"
        out += [f'<text x="24" y="{y + 5}">{name}</text>',
                f'<path d="M210 {y}h240" stroke="#e8eeeb" stroke-width="4"/>',
                f'<rect x="{206 + 2.4 * first:.1f}" y="{y - 13}" width="8" height="8" fill="#445893"/>',
                f'<path d="M{210 + 2.4 * old:.1f} {y}h{2.4 * (new - old):.1f}" stroke="{color}" stroke-width="5"/>',
                f'<circle cx="{210 + 2.4 * old:.1f}" cy="{y}" r="6" fill="white" stroke="#718078" stroke-width="2"/>',
                f'<circle cx="{210 + 2.4 * new:.1f}" cy="{y}" r="5" fill="{color}"/>',
                '<g text-anchor="end">',
                f'<text x="566" y="{y + 5}" fill="#445893">{first:.1f}%</text>',
                f'<text x="662" y="{y + 5}" fill="#586760">{old:.1f}%</text>',
                f'<text x="792" y="{y + 5}" font-weight="600">{new:.1f}%</text>',
                f'<text x="876" y="{y + 5}" fill="{color}">{change}</text></g>']
    out.append(f'<text x="24" y="{height - 17}" font-size="13" fill="#586760">'
               '0.1.3: tempo chooser off. String and fret: 34 eligible songs for 0.1.3, 36 for 0.1.7 and 0.1.8.</text>')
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
