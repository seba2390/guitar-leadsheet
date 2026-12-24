"""OVERVIEW.md: the balance of the songs and the timeline of scores, as tables. And <split>/data_statistics.md: what the
songs of train, validation and test are like."""
from collections import Counter
from pathlib import Path

from . import scores as sc
from .catalog import GENRES, METER_CLASSES, METERS, PITCHES, SPLITS, TUNINGS

FILE = Path(__file__).resolve().with_name("OVERVIEW.md")
ABOUT = {"train": "The models learn from these songs.",
         "validation": "These songs choose between versions, settings and models. No model learns from them.",
         "test": "These songs say how good a release is. They are scored for a release only and never guide anything."}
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
    shares = lambda some: ", ".join(f"{sum(s.split == k for s in some)} {k}" for k in SPLITS)
    checked = sum(s.traits == "file" for s in everything)
    out = ["# Benchmark overview", "", "Written by `python -m benchmark overview`; don't edit it by hand.", "",
           f"**{len(everything)} songs** by {len({s.artist for s in everything})} artists.",
           "", f"- **{n} spread evenly** over genres, time signatures, keys, tempos, tunings and decades: "
           f"{shares(songs)}. The tables count these; their last column or row counts the rest.",
           f"- **{len(extra)} extra**, mostly 4/4 in standard tuning: {shares(extra)}. "
           "Scored apart from the even ones.",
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
        c, x = Counter(map(of, songs)), Counter(map(of, extra))
        val, test = (Counter(of(s) for s in songs if s.split == k) for k in ("validation", "test"))
        out += ["", f"## {head}", ""]
        out += _table([head, "Songs", "Share", "Validation", "Test", "Extra"],
                      [[v, c[v], f"{100 * c[v] / n:.0f}%", val[v], test[v], x[v]] for v in order])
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


def statistics_file(split):
    return FILE.parent / split / "data_statistics.md"


def statistics(split, songs):
    """data_statistics.md of a split. Songs with a tab are counted apart: only those can be learned from or scored."""
    songs = [s for s in songs if s.split == split]
    ready = [s for s in songs if s.traits == "file"]
    out = [f"# Data statistics: {split}", "", "Written by `python -m benchmark overview`; don't edit it by hand.", "",
           f"{ABOUT[split]} [The benchmark's README](../README.md) explains the splits.", "",
           f"- **{len(songs)} songs** by {len({s.artist for s in songs})} artists are listed: "
           f"{sum(s.part == 'even' for s in songs)} even, {sum(s.part == 'extra' for s in songs)} extra.",
           f"- **{len(ready)} have their tab**, by {len({s.artist for s in ready})} artists: "
           f"{sum(s.part == 'even' for s in ready)} even, {sum(s.part == 'extra' for s in ready)} extra. Only these can be used "
           "so far, once their recording is confirmed too. Their traits are read from the tab; those of the others are estimates."]
    share = lambda k, of: f"{100 * k / len(of):.0f}%" if of else ""

    def counted(head, of, order, names=None):
        a, b = Counter(map(of, ready)), Counter(map(of, songs))
        out.extend(["", f"## {head}", ""] + _table([head, "With tab", "Share", "Listed", "Share"], [
            [(names or {}).get(v, v), a[v], share(a[v], ready), b[v], share(b[v], songs)] for v in order]))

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
    for head, some in (("with tab", ready), ("listed", songs)):
        cross = Counter((s.genre, s.meter_class) for s in some)
        out += ["", f"## Genre and time signature, songs {head}", ""]
        out += _table(["Genre", "4/4", "3/4", "6/8, 9/8, 12/8", "odd or changing", "All"],
                      [[name, *(cross[g, m] for m in METER_CLASSES), sum(cross[g, m] for m in METER_CLASSES)] for g, name in GENRES.items()])
    return "\n".join(out) + "\n"


def write(songs, scores):
    """Write all of them; returns the files."""
    texts = {FILE: text(songs, scores), **{statistics_file(k): statistics(k, songs) for k in SPLITS}}
    for file, content in texts.items():
        file.parent.mkdir(exist_ok=True)
        file.write_text(content, encoding="utf-8")
    return list(texts)
