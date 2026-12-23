"""Take in the .gp and .json of songs: copy them to data/ and replace the estimates in songs.csv."""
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
    return f"{m[1]}-{m[2]}" if m else None


def _doubts(tab, found, meta):
    """Where the .json says something else than the .gp."""
    view = meta.get("extra", {}).get("ug", {}).get("view", {}).get("meta", {})
    out, tonality = [], view.get("tonality") or ""
    if tonality:
        said = f"{tonality.removesuffix('m')} {'minor' if tonality.endswith('m') else 'major'}"
        if catalog.pitch(said) != catalog.pitch(found["key"]) or said.split()[1] != found["key"].split()[1]:
            out.append(f"key is {found['key']} in the .gp, {said} in the .json")
    if view.get("capo") and found["capo"] == "no":
        out.append(f"capo {view['capo']} only in the .json")
    return out


def take(songs, folder, data=catalog.DATA):
    """(the songs with what their files say, one line per file). Files keep their place in `folder`."""
    songs, lines = {s.id: s for s in songs}, []
    for gp in sorted(Path(folder).expanduser().glob("*.gp")):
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
        except Exception as e:  # one bad file must not stop the other thousand
            lines.append(f"{gp.name}: skipped, can't be read ({type(e).__name__}: {e})")
            continue
        old, new = songs[sid], replace(songs[sid], traits="file", **found)
        data.mkdir(exist_ok=True)
        shutil.copyfile(gp, data / f"{sid}.gp")
        shutil.copyfile(info, data / f"{sid}.json")
        changed = [f"{k} {getattr(old, k)} -> {v}" for k, v in found.items() if getattr(old, k) != v]
        doubts = _doubts(tab, found, meta) + ([] if tab.chords else ["no chords in the tab"])
        lines.append(f"{sid}: {', '.join(changed) or 'as estimated'}" + "".join(f"  ! {d}" for d in doubts))
        songs[sid] = new
    return list(songs.values()), lines
