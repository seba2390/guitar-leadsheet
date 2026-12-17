"""guitar-leadsheet: recording -> lead sheet (PDF/MIDI/Markdown).

    python -m leadsheet input/song.mp4 --title "Song"
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import harmony, render, rhythm, separate, transcribe, voicing


def cached(path: Path, fn):
    if path.exists():
        return json.loads(path.read_text())
    data = fn()
    path.write_text(json.dumps(data, indent=1))
    return data


def snap_segments(coarse, beats, min_beats=1):
    """Snap madmom chord boundaries to the nearest beat; drop empty segments."""
    beats = np.asarray(beats)
    idx = lambda t: int(np.argmin(np.abs(beats - t)))
    segs = []
    for s, e, lab in coarse:
        if lab == "N":
            continue
        b0, b1 = idx(s), idx(e)
        if e >= beats[-1]:
            b1 = len(beats)
        if b1 - b0 < min_beats:
            continue
        if segs and segs[-1]["b1"] != b0:
            segs[-1]["b1"] = b0  # close gaps so the sheet has no holes
        segs.append({"b0": b0, "b1": b1, "coarse": lab})
    return [s for s in segs if s["b1"] > s["b0"]]


def quantize_to_grid(segments, first_down, grid):
    """Snap chord changes to a half-bar grid (ties -> the earlier, stronger beat).

    Chord-recognition boundaries jitter by about a beat; real harmonic rhythm
    in song accompaniment is almost always on the bar or half bar.
    """
    end = segments[-1]["b0"] + segments[-1]["beats"]
    out = []
    for s in segments:
        rel = s["b0"] - first_down
        lo = (rel // grid) * grid
        q = lo if rel - lo <= grid - (rel - lo) else lo + grid
        s = {**s, "b0": first_down + q}
        if out and out[-1]["b0"] == s["b0"]:
            # two changes collapsed onto one grid point: keep the longer chord
            if s["beats"] > out[-1]["beats"]:
                out[-1] = s
            continue
        out.append(s)
    for a, b in zip(out, out[1:]):
        a["beats"] = b["b0"] - a["b0"]
    out[-1]["beats"] = max(grid, end - out[-1]["b0"])
    return [s for s in out if s["beats"] > 0]


def right_hand_pattern(notes, beats, beat_pos, bpb, threshold=0.4):
    beats = np.asarray(beats)
    downs = [i for i, p in enumerate(beat_pos) if p == 1]
    n_slots = bpb * 4
    treble, bass = np.zeros(n_slots), np.zeros(n_slots)
    bars = 0
    for a, b in zip(downs, downs[1:]):
        t0, t1 = beats[a], beats[b]
        if b - a != bpb:
            continue
        bars += 1
        hit_t, hit_b = set(), set()
        for n in notes:
            if t0 - 0.03 <= n["start"] < t1 - 0.03:
                q = int(round((n["start"] - t0) / (t1 - t0) * n_slots)) % n_slots
                (hit_b if n["pitch"] < 55 else hit_t).add(q)
        for q in hit_t:
            treble[q] += 1
        for q in hit_b:
            bass[q] += 1
    if not bars:
        return None
    return {"treble": [bool(x) for x in treble / bars >= threshold],
            "bass": [bool(x) for x in bass / bars >= threshold], "bars": bars}


def analyze(mix, guitar, out, title):
    print("2/5 tempo, beats, key, coarse chords (madmom)")
    rh = cached(out / "rhythm.json", lambda: rhythm.analyze_rhythm(str(mix)))
    key = cached(out / "key.json", lambda: rhythm.analyze_key(str(mix)))
    coarse = cached(out / "coarse_chords.json", lambda: rhythm.coarse_chords(str(mix)))

    print("3/5 transcribing guitar notes (Basic Pitch)")
    notes = cached(out / "notes.json", lambda: transcribe.transcribe(guitar, out / "guitar_notes.mid"))

    print("4/5 naming chords and finding voicings")
    beats = rh["beats"]
    bpb = rh["beats_per_bar"]
    first_down = rh["beat_pos"].index(1)
    segments = []
    for seg in snap_segments(coarse, beats):
        t0 = beats[seg["b0"]]
        t1 = beats[seg["b1"]] if seg["b1"] < len(beats) else notes and max(n["end"] for n in notes)
        sn = harmony.segment_notes(notes, t0, t1)
        pitches = voicing.pick_voicing_notes(sn)
        shape = voicing.fingering(pitches) if pitches else None
        if shape is None:
            continue
        # name the chord from the notes the shape actually contains,
        # so the symbol and the diagram can never disagree
        played = [voicing.TUNING[s] + f for s, f in enumerate(shape) if f is not None]
        prof = harmony.voicing_profile(played, sn)
        bass = min(played) % 12
        p_root, p_q = harmony.parse_madmom(seg["coarse"])
        root, q = harmony.name_chord(prof, bass, p_root, p_q)
        segments.append({
            "start": t0, "end": t1, "beats": seg["b1"] - seg["b0"], "b0": seg["b0"],
            "bar": (seg["b0"] - first_down) // bpb + 1,
            "root": root, "quality": q, "bass": bass, "coarse": seg["coarse"],
            "pitches": played, "shape": list(shape),
        })

    # Bar phase: put chord changes on beat 1 (harmonic-rhythm prior). The beat
    # tracker's downbeat is often a beat off in syncopated styles where the
    # changes are anticipated; lead sheets notate those on the downbeat.
    tracker_down = first_down
    phase_hits = [sum(1 for s in segments if (s["b0"] - ph) % bpb == 0) for ph in range(bpb)]
    first_down = int(np.argmax(phase_hits))
    segments = quantize_to_grid(segments, first_down, grid=max(1, bpb // 2))
    for s in segments:
        s["bar"] = (s["b0"] - first_down) // bpb + 1
        s["beat_in_bar"] = (s["b0"] - first_down) % bpb + 1

    tonal = harmony.tonality(segments, key)
    flats = tonal["flats"]
    for s in segments:
        s["chord"] = harmony.label(s["root"], s["quality"], s["bass"], flats)
    counts = Counter(s["chord"] for s in segments)
    for s in segments:
        s["uncertain"] = counts[s["chord"]] == 1

    # one representative shape per chord name: the most frequent one
    shapes = defaultdict(Counter)
    for s in segments:
        shapes[s["chord"]][tuple(s["shape"])] += 1
    # the right-hand pattern uses the same (harmonic) bar phase
    rh_pos = [((i - first_down) % bpb) + 1 for i in range(len(beats))]
    vocab = sorted(
        ({"chord": c, "shape": list(cnt.most_common(1)[0][0]), "count": sum(cnt.values())}
         for c, cnt in shapes.items()),
        key=lambda c: -c["count"],
    )
    pattern = right_hand_pattern(notes, beats, rh_pos, bpb)

    first_seg_beat = segments[0]["b0"]
    meta = {"title": title, "key": f"{tonal['tonic_name']} {tonal['mode']}", "tonality": tonal,
            "bpm": rh["bpm"], "beats_per_bar": bpb,
            "downbeat_shift_beats": (first_down - tracker_down) % bpb,
            "pickup_beats": (first_down - first_seg_beat) % bpb}

    return meta, segments, vocab, pattern


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="an audio/video file, or a YouTube / Instagram link")
    ap.add_argument("--title", default=None)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--device", default="cpu", help="Demucs device: cpu, mps or cuda")
    ap.add_argument("--cookies-from-browser", default=None,
                    help="for links that need you signed in (Instagram): chrome, brave, safari, firefox, ...")
    args = ap.parse_args()

    if separate.is_link(args.input):
        print("1/5 downloading the sound from the link")
        info = separate.link_info(args.input, args.cookies_from_browser)
        title = args.title or info.get("title") or info.get("id") or "Song"
        out = args.work / separate.slug(f"{title}-{info.get('id', '')}")
        out.mkdir(parents=True, exist_ok=True)
        source = separate.download(args.input, out, args.cookies_from_browser)
    else:
        source = Path(args.input)
        out = args.work / source.stem
        out.mkdir(parents=True, exist_ok=True)
        title = args.title or source.stem

    print("1/5 extracting audio + separating voice / guitar (Demucs)")
    try:
        mix = separate.extract_audio(source, out / "mix.wav")
    except SystemExit:
        if separate.is_link(args.input):
            source.unlink(missing_ok=True)  # don't reuse a silent download
        raise
    stems = separate.separate(mix, out / "stems", device=args.device)

    meta, segments, vocab, pattern = analyze(mix, stems["guitar"], out, title)

    print("5/5 rendering lead sheet (LilyPond)")
    (out / "analysis.json").write_text(json.dumps(
        {"meta": meta, "segments": segments, "vocab": vocab, "pattern": pattern}, indent=1))
    (out / "leadsheet.md").write_text(render.markdown_summary(meta, segments, vocab, pattern))
    pdf = render.render_pdf(render.lily_source(meta, segments, vocab, pattern, meta["tonality"]["flats"]), out)
    print(f"result: {out}")
    print(f"done: {pdf}\n      {out / 'leadsheet.md'}")


if __name__ == "__main__":
    main()
