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
    Rule("bars", 0.3, 1, "tab", "the guitar plays in {:.0%} of the bars, it must be 30%"),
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

# A song with several guitars never passes the rules above. Each stretch in which one of them plays alone can pass these
# instead, to teach and never to score (passages.py). The recording as a whole must still be the right one, by the same limits
RECORDING = tuple(r for r in RULES if r.name in ("other_version", "length", "pitch", "jump"))
PASSAGE = (
    Rule("strings", 6, 6, "tab", "a guitar with {:.0f} strings, it must be six"),
    Rule("unplayable", 0, 0.02, "tab", "{:.0%} of what the guitar plays can't be played by a hand"),
    Rule("seconds", 4, ANY, "tab", "only {:.1f} seconds long, it must be 4"),
    Rule("notes", 8, ANY, "tab", "only {:.0f} notes, it must be 8"),
    Rule("different", 3, ANY, "tab", "only {:.0f} different notes or chords, it must be 3"),
    Rule("level", -20, ANY, "recording", "the guitar can hardly be heard, {:.0f} dB below the whole"),
    Rule("jump", 0, 2, "recording", "the tab leaps {:.1f} seconds within it"),
    Rule("heard", 0.5, 1, "recording", "only {:.0%} of its notes are heard in the recording"),
    Rule("sure", 2.33, ANY, "recording", "so few notes that hearing them may be luck ({:.1f} deviations over it, 2.33 is 99 in 100)"),
    Rule("in_time", 0.8, 1, "recording", "only {:.0%} of its ten-second pieces are where the tab has them"),
    Rule("pitch", 0.05, 1, "recording", "it fits nearly as well in another key ({:+.2f})"),
    Rule("elsewhere", 0, 1, "recording", "its notes are heard as well at other moments ({:+.2f})"),
    Rule("lag", 0, 0.07, "recording", "its notes start {:.2f} seconds away from where the tab has them"),
    # the tab may lack a guitar: 90 in 100 windows of songs with one guitar are under each of these
    Rule("other", 0, 0.24, "recording", "{:.0%} of what sounds isn't in the tab: another guitar?"),
    Rule("crowd", 0, 2.03, "recording", "{:.1f} pitches sound for each one written: another guitar?"),
    Rule("width", 0, 0.36, "recording", "the guitar comes from several places ({:.2f}): another guitar?"),
)
PART_NOTES = 100  # what one guitar needs in all its passages together, as a whole song does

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
