"""Take in the .gp (or .gpx) and .json of songs: copy them to data/ and replace the estimates in songs.csv."""
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

from . import catalog, tabs


def _json_of(gp):
    for f in (gp.with_name(gp.name + ".meta.json"), gp.with_name(gp.name + ".json"), gp.with_suffix(".json")):
        if f.exists():
            return f
    return None


def song_id(url):
    """.../tab/jeff-buckley/hallelujah-official-2143565 -> jeff-buckley-hallelujah"""
    m = re.search(r"/tab/([^/]+)/(.+?)-official-\d+$", url or "")
    return re.sub("-+", "-", f"{m[1]}-{m[2]}").strip("-") if m else None


def _said_key(meta):
    said = meta.get("extra", {}).get("ug", {}).get("view", {}).get("meta", {}).get("tonality") or ""
    said = f"{said.removesuffix('m')} {'minor' if said.endswith('m') else 'major'}"
    return said if re.fullmatch(r"[A-G][#b]? (major|minor)", said) else None


def true_key(tab, meta):
    """(the key, whether it is sure). The .gp and the .json each name one and are both wrong at times:
    a tab whose key was never set says C major, and the relative major is often left standing."""
    a, b = tabs.key(tab), _said_key(meta)
    tonic = lambda k: catalog.PITCHES.index(catalog.pitch(k))
    if b is None or (tonic(a), a.split()[1]) == (tonic(b), b.split()[1]):
        return a, b is not None
    if a == "C major" or (a.endswith("major") and b.endswith("minor") and (tonic(b) + 3) % 12 == tonic(a)):
        return b, True
    fit_a, fit_b = tabs.key_fit(tab, a), tabs.key_fit(tab, b)
    return (a if fit_a > fit_b else b), abs(fit_a - fit_b) > 0.15


def take(songs, folder, data=catalog.DATA):
    """(the songs with what their files say, one line per file). Files keep their place in `folder`."""
    songs, lines = {s.id: s for s in songs}, []
    for gp in sorted(f for f in Path(folder).expanduser().iterdir() if f.suffix in (".gp", ".gpx")):
        info = _json_of(gp)
        if info is None:
            lines.append(f"{gp.name}: skipped, no .json next to it")
            continue
        try:
            meta = json.loads(info.read_text(encoding="utf-8"))
            sid = song_id(meta.get("source_url"))
            if sid not in songs:
                lines.append(f"{gp.name}: skipped, not in songs.csv")
                continue
            tab = tabs.read(gp)
            found = tabs.traits(tab)
            found["key"], key_sure = true_key(tab, meta)
            chords_sure = tabs.sure_chords(tab) is not None
            found["unscored"] = " ".join(["key"] * (not key_sure) + ["chords"] * (not chords_sure))
        except Exception as e:  # one bad file must not stop the other thousand
            lines.append(f"{gp.name}: skipped, can't be read ({type(e).__name__}: {e})")
            continue
        old, new = songs[sid], replace(songs[sid], traits="file", **found)
        data.mkdir(exist_ok=True)
        for f in (".gp", ".gpx"):
            (data / f"{sid}{f}").unlink(missing_ok=True)
        shutil.copyfile(gp, data / f"{sid}{gp.suffix}")
        shutil.copyfile(info, data / f"{sid}.json")
        changed = [f"{k} {getattr(old, k)} -> {v}" for k, v in found.items()
                   if k != "unscored" and getattr(old, k) != v]
        doubts = ["key not sure"] * (not key_sure)
        doubts += [] if chords_sure else ["chord names don't fit the notes" if tab.chords else "no chord names"]
        lines.append(f"{sid}: {', '.join(changed) or 'as estimated'}" + "".join(f"  ! {d}" for d in doubts))
        songs[sid] = new
    return list(songs.values()), lines
