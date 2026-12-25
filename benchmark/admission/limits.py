"""What a song must fulfil before anything may learn from it or be scored on it. Every limit is here and nowhere else.

A rule reads one number of passes.csv. A number that is missing fails: nothing passes because it wasn't looked at."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    name: str      # the number's column in passes.csv
    low: float     # the least it may be
    high: float    # the most it may be
    about: str     # "tab": no other recording can help. "recording": another video may
    says: str      # why a song fails, with {} for the number

    def broken(self, row):
        """Why the song fails this rule, or None."""
        value = row.get(self.name)
        if value in (None, ""):
            return f"{self.name} was never checked"
        return None if self.low <= float(value) <= self.high else self.says.format(float(value))


ANY = float("inf")
RULES = (
    # the tab
    Rule("guitars", 1, 1, "tab", "{:.0f} guitars in the tab, it must be one"),
    Rule("bars", 0.5, 1, "tab", "the guitar plays in {:.0%} of the bars, it must be half"),
    Rule("strings", 6, 6, "tab", "a guitar with {:.0f} strings, it must be six"),
    Rule("notes", 100, ANY, "tab", "only {:.0f} notes, it must be 100"),
    Rule("unplayable", 0, 0.02, "tab", "{:.0%} of what the guitar plays can't be played by a hand"),
    # the recording
    Rule("other_version", 0, 0, "recording", "the video's title says it is another version, such as live or a cover"),
    Rule("level", -20, ANY, "recording", "the guitar can hardly be heard, {:.0f} dB below the whole"),
    # the tab against the recording
    Rule("length", -7, 7, "recording", "the recording is {:+.1f} seconds longer (+) or shorter (-) than the tab, at most 7 are allowed"),
    Rule("pitch", 0, ANY, "recording", "the recording fits the tab better in another key: it isn't at the tab's pitch"),
    Rule("jump", 0, 2, "recording", "the tab leaps {:.1f} seconds to stay with the recording: one of them lacks a part"),
    Rule("in_time", 0.8, 1, "recording", "only {:.0%} of its ten-second pieces are where the tab has them"),
    Rule("heard", 0.5, 1, "recording", "only {:.0%} of the guitar's notes are heard in the recording"),
)
NUMBERS = [r.name for r in RULES]

# Data that isn't songs with a tab and a video, so that these rules say nothing about it. For training only. Nothing
# joins this list without the maintainer's word.
OUTSIDE = {"guitarset": "GuitarSet: clean guitar with a pickup on each string",
           "made": "notes made from the physics of strings",
           "band": "practice songs put together from Guitar-TECHS and SynthTab",
           "synthtab": "SynthTab: tabs without recordings"}


def broken(row, about=None):
    """Everything a song fails, as sentences; an empty list when it passes."""
    out = {k: [x for x in (r.broken(row) for r in RULES if r.about == k) if x] for k in ("tab", "recording")}
    if about:
        return out[about]
    looked = any(row.get(r.name) not in (None, "") for r in RULES if r.about == "recording")
    return out["tab"] + (out["recording"] if looked or not out["tab"] else [])  # a bad tab: no recording was looked at
