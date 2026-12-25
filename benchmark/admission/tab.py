"""Rules about the tab alone. Each function gives one number for limits.py to judge."""
import re
from collections import defaultdict

from .. import tabs

NOT_PLAYED = r"@\$"  # the track "@$Chords$@" that Ultimate Guitar adds: nobody plays it
SUNG = r"vocal|vox|voice|sing|choir"
OTHER = r"bass|drum|perc|piano|key|organ|synth|string|violin|viola|cello|horn|sax|trumpet|flute|brass"
GUITAR = r"guitar|gtr|gitar"
HIGHEST = 24  # frets, counted from the nut
SPAN = 6      # frets one hand can reach over at once


def guitars(tab):
    """Every track that is a guitar: by its sound or by its name, whatever its number of strings from six up."""
    def is_one(t):
        if not t.notes or len(t.tuning) < 6 or not all(t.tuning) or re.search(NOT_PLAYED, t.name):
            return False
        if re.search(GUITAR, t.name, re.I) and not re.search("bass", t.name, re.I):
            return True
        if re.search(SUNG, t.name, re.I):
            return False
        return t.program in range(24, 32) if t.program is not None else not re.search(OTHER, t.name, re.I)
    return [t for t in tab.tracks if is_one(t)]


def share_of_bars(tab):
    """In how much of the bars the main guitar plays, 0 to 1."""
    return tabs.guitar_share(tab)


def strings(tab):
    main = tabs.main_guitar(tab)
    return len(main.tuning) if main else 0


def notes(tab):
    main = tabs.main_guitar(tab)
    return len(main.notes) if main else 0


def unplayable(tab):
    """How much of what the main guitar plays no hand can: past the last fret, two notes on one string, or a
    stretch over more than SPAN frets. 0 to 1, by moments."""
    main, at = tabs.main_guitar(tab), defaultdict(list)
    if main is None or not main.notes:
        return 1.0
    for n in main.notes:
        at[round(n.start, 3)].append(n)

    def bad(played):
        frets = [n.fret for n in played if n.fret]
        return (max(n.fret for n in played) + main.capo > HIGHEST or len({n.string for n in played}) < len(played)
                or (frets and max(frets) - min(frets) > SPAN))
    return sum(map(bool, map(bad, at.values()))) / len(at)


def measure(tab):
    return {"guitars": len(guitars(tab)), "bars": share_of_bars(tab), "strings": strings(tab), "notes": notes(tab),
            "unplayable": unplayable(tab)}
