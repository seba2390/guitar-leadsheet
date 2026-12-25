"""passes.csv: what was measured of every song that passed. Those that failed are in data/failed.csv, which is never committed.

No file says "passed". That is worked out from the numbers each time, so a pass can't be written by hand, and one
that was given under other limits doesn't count."""
import csv
import functools
import hashlib
from pathlib import Path

from . import limits

HERE = Path(__file__).resolve().parent
FILE = HERE.parent / "passes.csv"
FAILED = HERE.parent / "data" / "failed.csv"
MEASURING = ("tab.py", "recording.py", "match.py")  # the code that the numbers come from
COLUMNS = ["id", "tab", "audio", "measured_by", *limits.NUMBERS]


class NotAdmitted(Exception):
    """Something wanted to use a song that hasn't passed. Never catch this to go on: see README.md beside this file."""


@functools.lru_cache
def measured_by():
    """A fingerprint of the measuring code: numbers from older code must be measured again. Comments don't count."""
    lines = [x.rstrip() for f in MEASURING for x in (HERE / f).read_text(encoding="utf-8").splitlines()]
    return hashlib.sha256("\n".join(x for x in lines if x and not x.lstrip().startswith("#")).encode()).hexdigest()[:10]


@functools.lru_cache(maxsize=None)
def _print_of(path, size, changed):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def fingerprint(path):
    s = Path(path).stat()
    return _print_of(str(path), s.st_size, s.st_mtime_ns)


def load(path=FILE):
    """{song id: its row}, of the songs that failed too where this machine knows them."""
    files = [Path(p) for p in ((FAILED, path) if path == FILE else (path,)) if Path(p).exists()]
    return {i: r for p in files for i, r in _read(str(p), p.stat().st_mtime_ns).items()}


@functools.lru_cache(maxsize=4)
def _read(path, changed):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def save(rows, path=FILE, failed=FAILED):
    """The songs that pass to `path`, the others to `failed`."""
    fine = {i: r for i, r in rows.items() if not limits.broken(r)}
    _write(fine, path)
    if len(fine) < len(rows) or Path(failed).exists():
        Path(failed).parent.mkdir(exist_ok=True)
        _write({i: r for i, r in rows.items() if i not in fine}, failed)


def _write(rows, path):
    def text(v):
        return "" if v is None else f"{v:.4g}" if isinstance(v, float) else v
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, restval="", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({k: text(v) for k, v in rows[i].items()} for i in sorted(rows))


def why_not(sid, rows):
    """Everything that keeps a song out, as sentences; an empty list when it has a valid pass."""
    row = rows.get(sid)
    if row is None:
        return ["it was never checked"]
    out = limits.broken(row)
    if row.get("measured_by") != measured_by():
        out.append("it was checked by older rules")
    if not row.get("tab") or not row.get("audio"):
        out.append("its tab or its recording is missing")
    return out


def settled(sid, tab, audio, rows):
    """Whether these very files were checked by these very rules, so that checking them again would say the same."""
    row = rows.get(sid, {})
    same = lambda which, file: file is not None and row.get(which) == fingerprint(file)
    if row.get("measured_by") != measured_by() or not same("tab", tab):
        return False
    return same("audio", audio) if row.get("audio") else bool(limits.broken(row, "tab"))


def demand(ids, what, rows=None):
    """Stop unless every one of these songs has a valid pass. `what` is what wanted to use them."""
    rows = load() if rows is None else rows
    bad = {i: why for i in sorted(set(map(str, ids))) if (why := why_not(i, rows))}
    if bad:
        some = [f"  {i}: {'; '.join(why)}" for i, why in list(bad.items())[:20]]
        raise NotAdmitted("\n".join([f"{what} has {len(bad)} songs without a valid pass (benchmark/admission/README.md):", *some,
                                     *([f"  and {len(bad) - 20} more"] if len(bad) > 20 else [])]))


def same_file(sid, path, which, rows=None):
    """Stop when a song hasn't passed, or its file (`which`: "tab" or "audio") isn't the one that was checked."""
    rows = load() if rows is None else rows
    demand([sid], "this script", rows)
    if fingerprint(path) != rows[sid][which]:
        raise NotAdmitted(f"{sid}: its {which} isn't the file that was checked. Run python -m benchmark admit {sid}")
    return path
