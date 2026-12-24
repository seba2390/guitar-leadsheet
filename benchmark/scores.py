"""scores.csv: what each engine version scored. Lines are only ever added."""
import csv
import datetime
from dataclasses import dataclass, fields
from pathlib import Path

SCORES = Path(__file__).resolve().with_name("scores.csv")

# the first batch was scored before train and validation were apart
SETS = {"batch1-train-validation": "Train and validation songs of the first batch, 2026-12-23",
        "batch1-test": "Test songs of the first batch, 2026-12-23",
        "batch2-train": "Train songs of the first two batches, 2026-12-24",
        "batch2-validation": "Validation songs of the first two batches, 2026-12-24",
        "batch2-test": "Test songs of the first two batches, 2026-12-24"}
METRICS = {"root": "Chord root right (% of time)", "majmin": "Major/minor right (% of time)",
           "sevenths": "Sevenths right (% of time)",
           "key": "Key right (%)", "meter": "Time signature right (%)", "tempo": "Tempo right (%)",
           "key_near": "Key right or related (%)", "tempo_level": "Tempo, or half or double it (%)",
           "notes_p": "Notes someone plays (%)", "notes_r": "Main guitar's notes found (%)",
           "beat_f": "Beats (F, %)", "downbeat_f": "Bar lines (F, %)", "notes_f": "Notes (F, %)",
           "string": "Notes on the right string (%)", "voicing": "Voicing exactly right (% of time)",
           "voicing_notes": "Notes of the voicing right (% of time)",
           "tuning": "Open strings right, as they sound (%)", "capo": "Capo right (%)",
           "fret": "Right string and fret, any tuning (%)", "shape": "Voicing exactly right, any tuning (% of time)"}


@dataclass(frozen=True)
class Score:
    date: str      # of the measurement, 2026-12-22
    version: str   # of the engine
    set: str       # a key of SETS
    metric: str    # a key of METRICS
    value: float   # 0-100, higher is better


FIELDS = [f.name for f in fields(Score)]


def load(path=SCORES):
    with open(path, newline="", encoding="utf-8") as f:
        return [Score(**{**r, "value": float(r["value"])}) for r in csv.DictReader(f)]


def save(scores, path=SCORES):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows([getattr(s, k) for k in FIELDS] for s in scores)


def problems(scores):
    out, seen = [], set()
    for s in scores:
        name = f"{s.version} {s.set} {s.metric}"
        if (s.version, s.set, s.metric) in seen:
            out.append(f"{name}: scored twice")
        seen.add((s.version, s.set, s.metric))
        if s.set not in SETS or s.metric not in METRICS:
            out.append(f"{name}: unknown set or metric")
        if not 0 <= s.value <= 100:
            out.append(f"{name}: {s.value} isn't between 0 and 100")
        try:
            datetime.date.fromisoformat(s.date)
        except ValueError:
            out.append(f"{name}: {s.date!r} isn't a date")
    return out
