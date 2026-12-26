"""passages.csv: what was measured of every passage that passed. A *part* is one guitar of a song with several, and only
in the passages where it plays alone. Its id is the song's, `~` and the track's number: `artist-title~3`.

As in passes.py no file says "passed": that is worked out from the numbers each time, so a change of the tab, the
recording, the annotation, a limit or the measuring code takes the pass away. Parts teach models. They are never scored,
never in songs.csv, and only of songs in the train split whose artist has no validation or test song."""
import csv
import functools
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import limits, passes

HERE = Path(__file__).resolve().parent
FILE = HERE.parent / "passages.csv"
FAILED = HERE.parent / "data" / "passages-failed.csv"  # never committed
MEASURING = (*passes.MEASURING, "passages.py", "second.py")
MARK = "~"
PLACE = ["track", "first", "last", "start", "end", "from", "to"]  # bars; seconds of the tab; seconds of the recording
SONG = [f"song_{r.name}" for r in limits.RECORDING]
COLUMNS = ["id", *PLACE, "tab", "audio", "guide", "measured_by", *SONG, *(r.name for r in limits.PASSAGE)]


@dataclass(frozen=True)
class Part:
    id: str        # artist-title~3
    song: str      # artist-title
    track: int     # its place in the tab, from 1
    spans: tuple   # ((start, end) in the tab's seconds, ...)


@functools.lru_cache
def measured_by():
    lines = [x.rstrip() for f in MEASURING if (HERE / f).exists() for x in (HERE / f).read_text(encoding="utf-8").splitlines()]
    return hashlib.sha256("\n".join(x for x in lines if x and not x.lstrip().startswith("#")).encode()).hexdigest()[:10]


def is_part(sid):
    return MARK in sid


def song_of(sid):
    return sid.split(MARK)[0]


def why_not(row):
    """Everything that keeps a passage out by itself, as sentences. `enough` looks at a guitar's passages together."""
    out = [x for r in limits.RECORDING if (x := r.broken({r.name: row.get(f"song_{r.name}")}))]
    out += [x for r in limits.PASSAGE if (x := r.broken(row))]
    if row.get("measured_by") != measured_by():
        out.append("it was checked by older rules")
    if not all(row.get(k) for k in ("tab", "audio", "guide")):
        out.append("its tab, recording or annotation is missing")
    return out


def admitted(rows):
    """{part id: its rows}, of the guitars that have enough in the passages that pass."""
    of = defaultdict(list)
    for r in rows:
        if not why_not(r):
            of[f"{r['id']}{MARK}{int(r['track'])}"].append(r)
    return {k: v for k, v in of.items() if sum(float(r["notes"]) for r in v) >= limits.PART_NOTES}


def load(path=FILE):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(rows, path=FILE, failed=FAILED):
    """The passages of guitars that pass to `path`, the others to `failed`."""
    fine = {id(r) for v in admitted(rows).values() for r in v}
    for file, some in ((path, [r for r in rows if id(r) in fine]), (failed, [r for r in rows if id(r) not in fine])):
        Path(file).parent.mkdir(exist_ok=True)
        with open(file, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS, restval="", extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            text = lambda v: f"{v:.5g}" if isinstance(v, float) else v
            w.writerows({k: text(v) for k, v in r.items()} for r in sorted(some, key=lambda r: (r["id"], int(r["track"]), float(r["start"]))))


def parts(rows=None):
    """{part id: Part} of all that passed."""
    out = {}
    for pid, some in admitted(load() if rows is None else rows).items():
        out[pid] = Part(pid, song_of(pid), int(pid.split(MARK)[1]), tuple(sorted((float(r["start"]), float(r["end"])) for r in some)))
    return out


def demand(ids, what, rows=None):
    """Stop unless every one of these parts has a valid pass."""
    known = parts(rows)
    if bad := sorted(set(map(str, ids)) - set(known)):
        raise passes.NotAdmitted(f"{what} has {len(bad)} parts without a valid pass (benchmark/admission/README.md): {', '.join(bad[:20])}")
    return {i: known[i] for i in ids}


def same_file(pid, path, which, rows=None):
    """Stop when a part hasn't passed, or its song's file (`which`: "tab" or "audio") isn't the one that was checked."""
    rows = load() if rows is None else rows
    demand([pid], "this script", rows)
    if {r[which] for r in admitted(rows)[pid]} != {passes.fingerprint(path)}:
        raise passes.NotAdmitted(f"{pid}: its {which} isn't the file that was checked")
    return path
