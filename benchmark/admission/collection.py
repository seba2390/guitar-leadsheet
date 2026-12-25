"""Rules about the songs together: none twice, and no artist in two splits."""
import re
from collections import defaultdict

from ..recordings import _plain


def _title(song):
    """The title without what stands in brackets or after a dash: "Layla (Unplugged)" and "Layla" are one song."""
    return _plain(re.sub(r"\(.*?\)|\[.*?\]| - .*", "", song.title)) or _plain(song.title)


def twins(songs, rows):
    """{song: the song listed before it that it is the same as}: the same artist and title, tab or recording."""
    seen, out = {}, {}
    for s in songs:
        row = rows.get(s.id, {})
        marks = [("song", _plain(s.artist), _title(s)), *((k, row[k]) for k in ("tab", "audio") if row.get(k))]
        first = next((seen[m] for m in marks if m in seen), None)
        if first:
            out[s.id] = first
        for m in marks:
            seen.setdefault(m, first or s.id)
    return out


def split_artists(songs):
    """{artist: the splits it is in}, of those in more than one."""
    of = defaultdict(set)
    for s in songs:
        of[_plain(s.artist)].add(s.split)
    return {a: sorted(x) for a, x in of.items() if len(x) > 1}


def problems(songs, rows):
    return ([f"{a}: the same song as {b}" for a, b in twins(songs, rows).items()]
            + [f"{a}: an artist in both {' and '.join(x)}" for a, x in split_artists(songs).items()])
