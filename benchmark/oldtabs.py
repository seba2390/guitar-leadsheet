"""Reads the tabs of Guitar Pro 3, 4 and 5 (.gp3, .gp4, .gp5) into the same tabs.Tab as the newer ones.

Needs PyGuitarPro (`pip install PyGuitarPro`), which only the benchmark uses. Chord names are left out: these files
have few, and none that say what sounds.
"""
import xml.etree.ElementTree as ET

from . import tabs

QUARTER = 960


def _master(header, signs, jumps):
    """A bar as the newer files write it, for tabs._play_order."""
    m = ET.Element("MasterBar")
    if header.isRepeatOpen or header.repeatClose > 0:
        ET.SubElement(m, "Repeat", start=str(header.isRepeatOpen).lower(), end=str(header.repeatClose > 0).lower(),
                      count=str(header.repeatClose + 1))
    if header.repeatAlternative:
        ET.SubElement(m, "AlternateEndings").text = " ".join(str(k + 1) for k in range(8) if header.repeatAlternative >> k & 1)
    marks = ET.SubElement(m, "Directions")
    for tag, sign in (("Target", signs), ("Jump", jumps)):
        if sign is not None:
            ET.SubElement(marks, tag).text = sign.name.title().replace(" ", "")  # "Da Capo al Coda" -> DaCapoAlCoda
    return m


def read(path):
    import guitarpro
    song = guitarpro.parse(str(path))
    headers = song.measureHeaders
    quarters = [4 * h.timeSignature.numerator / h.timeSignature.denominator.value for h in headers]
    place = lambda i, beat: max((beat.start - headers[i].start) / QUARTER, 0.0)
    marks = {(0, 0.0): float(song.tempo)}
    for track in song.tracks:
        for i, measure in enumerate(track.measures):
            for beat in (b for v in measure.voices for b in v.beats):
                change = beat.effect.mixTableChange
                if change is not None and change.tempo is not None and change.tempo.value > 0:
                    marks[i, min(place(i, beat) / quarters[i], 1.0)] = float(change.tempo.value)
    clock = tabs._Clock([(i, p, bpm, False) for (i, p), bpm in sorted(marks.items())], quarters)

    order, bars, tempos, t = tabs._play_order([_master(h, h.direction, h.fromDirection) for h in headers]), [], [], 0.0
    for i in order:
        sharps, minor = headers[i].keySignature.value
        names, end = tabs.MINOR if minor else tabs.MAJOR, t + clock.seconds(i, quarters[i])
        key = names[1][sharps] if sharps >= 0 else names[0][sharps]
        time = headers[i].timeSignature
        bars.append(tabs.Bar(t, end, f"{time.numerator}/{time.denominator.value}", f"{key} {'minor' if minor else 'major'}",
                             headers[i].marker.title.strip() if headers[i].marker else ""))
        tempos += [(t + clock.seconds(i, q), bpm) for q, bpm, _ in clock.bar(i)]
        t = end

    tracks = []
    for tr in song.tracks:
        tuning = () if tr.isPercussionTrack else tuple(s.value for s in reversed(tr.strings))
        track, ringing = tabs.Track(tr.name.strip(), tuning, tr.offset, program=None if tr.isPercussionTrack else tr.channel.instrument), {}
        for i, bar in zip(order, bars) if tuning else ():
            for beat in (b for v in tr.measures[i].voices for b in v.beats):
                q = place(i, beat)
                a, z = (bar.start + clock.seconds(i, x) for x in (q, q + beat.duration.time / QUARTER))
                for n in beat.notes:
                    string = len(tuning) - n.string
                    if n.type is guitarpro.NoteType.tie and string in ringing:
                        ringing[string].end = z
                    elif n.type is guitarpro.NoteType.normal:
                        ringing[string] = tabs.Note(a, z, string, n.value, tuning[string] + tr.offset + n.value)
                        track.notes.append(ringing[string])
        track.notes.sort(key=lambda n: (n.start, n.string))
        tracks.append(track)
    return tabs.Tab(song.title.strip(), song.artist.strip(), song.album.strip(), bars, tempos, [], [], 0, tracks)
