"""The analysis: from a recording (and its guitar stem) to everything on the sheet.

    res = analyze_audio(mix_wav, guitar_wav, out_dir, title, options)

Stages: rhythm (beats, downbeats, meter, tempo) -> chord evidence per beat ->
joint chord decoding -> voicings -> key and mode -> tablature -> right hand.
The networks run once and are cached in `out_dir` (feat_*.npz), so re-running
with other options is quick.
"""
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import chords, features, fretnet, harmony, meter, shapes, tab

PC = harmony.PC_SHARP


def _opt(options, key, default, cast=str):
    v = (options or {}).get(key, default)
    if cast is bool and isinstance(v, str):
        return v.lower() in ("1", "true", "yes", "on")
    return cast(v)


def chord_params(options):
    p = dict(chords.DEFAULT_PARAMS)
    for k, v in (options or {}).items():
        if k in p and k != "detail":
            p[k] = float(v)
    p["detail"] = (options or {}).get("detail", p["detail"])
    return p


def analyze_audio(mix: Path, guitar: Path, out: Path, title: str, options=None, progress=print):
    options = dict(options or {})
    fresh = _opt(options, "fresh", False, bool)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    t = time.time()

    # ---- networks (cached)
    act = features.downbeat_activations(mix, out, fresh)
    timings["beats_net"] = time.time() - t; t = time.time()
    crf = features.chord_potentials(mix, out, fresh)
    chroma = features.deep_chroma(guitar, out, fresh)
    keyp = features.key_probabilities(mix, out, fresh)
    timings["harmony_nets"] = time.time() - t; t = time.time()
    progress("3/5 transcribing guitar notes (Basic Pitch)")
    bp = features.basic_pitch(guitar, out, fresh, onset_threshold=float(options.get("bp_onset", 0.5)),
                              frame_threshold=float(options.get("bp_frame", 0.4)))
    use_fn = options.get("fretnet", "on") != "off"
    fnet = features.fretnet(guitar, out, fresh, options.get("fn_device")) if use_fn else None
    timings["notes_net"] = time.time() - t; t = time.time()
    duration = float(len(act) / 100.0)

    # ---- rhythm
    progress("4/5 naming chords and finding voicings")
    # madmom's chord network hears the whole mix: worth more against notes from
    # guitar separated out of a band than against a guitar recorded alone
    separated = Path(guitar).resolve() != Path(mix).resolve()
    options.setdefault("w_crf", 2.0 if separated else 1.0)
    params = chord_params(options)
    if separated:  # ... and a band's chords change less often than its notes suggest
        for k in ("change_down", "change_mid", "change_off"):
            if k not in options:
                params[k] *= 2.0

    def decode(rh):
        """Chords on a beat grid in each bar phase; the tracker's phase unless the
        harmony says otherwise. -> (best, per-phase (total, changes, share on bar))."""
        beats = np.asarray(rh["beats"])
        intervals = chords.beat_intervals(beats, duration)
        scores, nscore, feats = chords.beat_evidence(intervals, crf, chroma, bp, params)
        bpb = rh["beats_per_bar"]
        best, phases = None, []
        for phase in range(bpb):
            pos = [((i - phase) % bpb) + 1 for i in range(len(beats))]
            path, total = chords.viterbi(scores, nscore, pos, bpb, params, return_score=True)
            db = rh["downbeat_strength"]
            beat_term = float(np.mean([db[i] for i in range(len(beats)) if pos[i] == 1])) if len(beats) else 0
            s = total + float((options or {}).get("w_downbeat", 0.0)) * beat_term * len(beats) / bpb / 4
            changes = [i for i in range(1, len(path)) if path[i] != path[i - 1]]
            phases.append((float(total), len(changes),
                           float(np.mean([pos[i] == 1 for i in changes])) if changes else 0.0))
            if best is None or s > best[0]:
                best = (s, phase, pos, path)
        return (rh, beats, intervals, feats, bpb) + best[1:], phases

    rh = meter.track(act, options)
    grid, phases = decode(rh)
    # the beat level: the tracker locks on to half or double the beat a reader
    # counts; a fitted chooser weighs those grids against each other. Not for
    # a beat heard in three (6/8, 12/8): doubling that loses the compound meter.
    model = meter.tempo_model()
    tempo_alts = [{"bpm": rh["bpm"], "meter": rh["meter"], "score": None}]
    if (model is not None and options.get("tempo_choice", "auto") != "off"
            and "min_bpm" not in options and "max_bpm" not in options and len(rh["beats"]) >= 8
            and rh["beat_unit"] == 4):
        def x_of(g, ph, ratio):
            return meter.grid_features(act, g[1], bp["notes"], ph, g[4], g[0]["bpm"], ratio)
        best_s = meter.grid_score(model, x_of(grid, phases, 1.0))
        tempo_alts[0]["score"] = round(best_s, 3)
        for ratio in model.get("ratios", meter.TEMPO_RATIOS):
            target = rh["bpm"] * ratio
            if not 30 <= target <= 320:
                continue
            rh2 = meter.track(act, {**options, "min_bpm": target * 0.9, "max_bpm": target * 1.1})
            if len(rh2["beats"]) < 8:
                continue
            g2, ph2 = decode(rh2)
            s2 = meter.grid_score(model, x_of(g2, ph2, ratio))
            tempo_alts.append({"bpm": rh2["bpm"], "meter": rh2["meter"], "score": round(s2, 3)})
            if s2 > best_s:
                best_s, grid = s2, g2
    rh, beats, intervals, feats, bpb, phase, beat_pos, path = grid
    timings["chords"] = time.time() - t; t = time.time()

    segs = chords.segments_from_path(path, intervals)
    segs = [s for s in segs if s["root"] is not None]
    # ---- segment-level quality + voicing (jointly, so symbol and diagram agree)
    allowed = chords._allowed(params["detail"])
    cand_list = []
    for s in segs:
        sal = np.mean([feats[i]["sal"] * (intervals[i, 1] - intervals[i, 0]) for i in range(s["b0"], s["b1"])], axis=0)
        pc, bass, _ = chords.fold(sal)
        s["pc"] = pc
        s["bass_pc"] = int(np.argmax(bass)) if bass.sum() > 0 else s["root"]
        ev = shapes.evidence_vector(_voicing_salience(bp, s["start"], s["end"],
                                                      float(options.get("events_weight", 0.7))),
                                    float(options.get("deharm", 0.0)))
        s["evidence"] = ev
        lowp = _bass_note(bp["notes"], s["start"], s["end"])
        # the pitches the note events pick out: a shape playing exactly these wins ties
        heard = shapes.heard_pitches(bp["notes"], s["start"], s["end"])
        fll = None
        if fnet is not None:  # which fret FretNet hears on each string
            pr = fretnet.shape_probs(fnet["frets"], s["start"], s["end"])
            if pr is not None:
                fll = shapes.fret_loglik(pr, float(options.get("fn_played", 0.2)))
        # roots to try: the decoder's, plus the two the segment's notes like best
        tmpl = chords.template_scores(pc, params) + params["w_prior"] * chords.PRIOR[None, :]
        tmpl[:, ~allowed] = -1e9
        by_root = tmpl.max(axis=1)
        others = [int(r) for r in np.argsort(-by_root) if r != s["root"]][:int(options.get("alt_roots", 2))]
        ids, scs, roots = [], [], []
        w_fret = float(options.get("w_fret", 0.3))
        lock = options.get("fn_lock", "auto")
        fn_lock = lock == "on" or (lock == "auto" and Path(guitar).resolve() != Path(mix).resolve())
        for r in [s["root"]] + others:
            t_scores = tmpl[r]
            bonus = 0.6 * (t_scores - t_scores.max())
            if r == s["root"]:
                fam = s["quality"]  # the decoder's family for this segment
                bonus[chords.FAM_OF != chords.FAMILIES.index(fam)] -= 0.5
                bonus += float(options.get("root_bonus", 0.6))
            else:
                bonus += 0.6 * (by_root[r] - by_root[s["root"]]) - 0.2
            kw = dict(allowed_q=allowed, q_bonus=bonus, bass_pitch=lowp,
                      tau=float(options.get("tau", 0.35)), miss=float(options.get("miss", 0.9)), top=15,
                      heard=heard, heard_bonus=float(options.get("heard", 0.6)))
            idx, sc = shapes.candidates(ev, r, **kw)
            if fll is not None and len(idx):
                # FretNet chooses among this root's shapes; the root itself is
                # still decided by the scores without it (below), as FretNet
                # hears guitar separated from a band less well
                idx_f, sc_f = shapes.candidates(ev, r, fret_ll=fll, w_fret=w_fret, top=60,
                                                **{k: v for k, v in kw.items() if k != "top"})
                # ... and, on guitar separated from a band (which it hears less
                # well), only among the shapes that spell the same chord
                q0 = shapes.quality_of(int(idx[int(np.argmax(sc))]), r)
                same = np.array([shapes.quality_of(int(i), r) == q0 or not fn_lock for i in idx_f], bool)
                if not fn_lock:
                    idx, sc = idx_f[:15], sc_f[:15]
                elif same.any():
                    idx_f, sc_f = idx_f[same][:15], sc_f[same][:15]
                    sc_f = sc_f - float(sc_f.max()) + float(sc.max())  # same best score as before
                    idx, sc = idx_f, sc_f
            ids.append(idx); scs.append(sc); roots += [r] * len(idx)
        idx, sc = np.concatenate(ids).astype(int), np.concatenate(scs)
        order = np.argsort(-sc)[:25]
        s["_roots"] = [roots[i] for i in order]
        cand_list.append((idx[order], sc[order]))
    keep = [i for i, c in enumerate(cand_list) if len(c[0])]
    segs = [segs[i] for i in keep]
    smooth_in = [cand_list[i] for i in keep]
    pool = float(options.get("pool", 0.0))
    if pool > 0:
        # a player keeps to one voicing for a chord: each shape also earns the
        # support it has wherever else the same chord root sounds
        support = defaultdict(lambda: defaultdict(float))
        for s, (idx, sc) in zip(segs, smooth_in):
            w = np.exp(sc - sc.max())
            w = w / w.sum() * min(s["end"] - s["start"], 8.0)
            for i, x in zip(idx, w):
                support[s["root"]][int(i)] += float(x)
        pooled = []
        for s, (idx, sc) in zip(segs, smooth_in):
            sup = support[s["root"]]
            tot = sum(sup.values()) or 1.0
            pooled.append((idx, sc + pool * np.log(np.array([sup.get(int(i), 0.0) for i in idx]) / tot + 0.02)))
        smooth_in = pooled
    chosen = shapes.smooth(smooth_in)
    for s, idx, (cidx, _) in zip(segs, chosen, smooth_in):
        s["root"] = s.pop("_roots")[int(np.nonzero(cidx == idx)[0][0])]
        s["shape"] = shapes.shape_of(idx)
        s["pitches"] = shapes.pitches_of(idx)
        q = shapes.quality_of(idx, s["root"])
        s["quality"] = q if q is not None else {"maj": "", "min": "m", "dim": "dim", "aug": "aug",
                                                "sus": "sus4", "5": "5"}.get(s["quality"], s["quality"])
        s["bass"] = min(s["pitches"]) % 12
    segs = _merge_same(segs)
    timings["voicings"] = time.time() - t; t = time.time()

    # ---- bars
    first_down = beat_pos.index(1) if 1 in beat_pos else 0
    for s in segs:
        s["beats"] = s["b1"] - s["b0"]
        s["bar"] = (s["b0"] - first_down) // bpb + 1
        s["beat_in_bar"] = (s["b0"] - first_down) % bpb + 1

    # ---- key and mode
    key_opts = {k[4:]: float(v) for k, v in options.items() if k.startswith("key_")}
    tonal = harmony.tonality_v2(segs, keyp, **key_opts)
    flats = tonal["flats"]
    for s in segs:
        s["chord"] = harmony.label(s["root"], s["quality"], s["bass"], flats)
    counts = Counter(s["chord"] for s in segs)
    for s in segs:
        s["uncertain"] = counts[s["chord"]] == 1 and s["beats"] <= bpb
    shapes_by = defaultdict(Counter)
    for s in segs:
        shapes_by[s["chord"]][tuple(s["shape"])] += s["beats"]
    vocab = sorted(({"chord": c, "shape": list(cnt.most_common(1)[0][0]),
                     "count": sum(1 for s in segs if s["chord"] == c),
                     "alternatives": [list(k) for k, _ in cnt.most_common()[1:3]]}
                    for c, cnt in shapes_by.items()), key=lambda c: -c["count"])

    # ---- tablature (every note, on a string)
    notes = bp["notes"]
    tab_params = {k[4:]: float(v) for k, v in options.items() if k.startswith("tab_")}
    source = options.get("tab_source", "hybrid")
    if fnet is not None and source == "fretnet":
        # FretNet's own notes: string and fret heard together
        tab_notes = fretnet.notes(fnet["frets"], fnet["onsets"],
                                  onset_threshold=float(options.get("fn_onset", 0.5)),
                                  min_prob=float(options.get("fn_min_prob", 0.4)))
    elif fnet is not None and source == "hybrid":
        # Basic Pitch's notes (it misses fewer), each on the string FretNet hears it on
        tab_notes = fretnet.assign_strings(tab.clean(notes, lambda t: None, {**tab.PARAMS, **tab_params}),
                                           fnet["frets"]) if notes else []
    else:
        tab_notes = tab.assign(notes, segs, beats, tab_params) if notes else []
    timings["tab"] = time.time() - t; t = time.time()

    pattern = right_hand_pattern(notes, list(beats), beat_pos, bpb,
                                 subdiv=3 if rh["beat_unit"] == 8 else 4) if notes else None

    downbeats = [float(beats[i]) for i, p in enumerate(beat_pos) if p == 1]
    first_seg_beat = segs[0]["b0"] if segs else 0
    meta = {"title": title, "key": f"{tonal['tonic_name']} {tonal['mode']}", "tonality": tonal,
            "bpm": rh["bpm"], "tempo_alternatives": tempo_alts, "beats_per_bar": bpb, "meter": rh["meter"],
            "beat_unit": rh["beat_unit"], "swing": rh.get("swing"), "feel": rh.get("feel", "straight"),
            "pickup_beats": (first_down - first_seg_beat) % bpb,
            "downbeat_shift_beats": (phase - rh["first_downbeat"]) % bpb,
            "duration": duration, "engine": "v2", "options": options, "timings": timings}
    for s in segs:
        for k in ("pc", "evidence", "b1"):
            s.pop(k, None)
        s["bass_pc"] = int(s["bass_pc"])
    return {"meta": meta, "segments": segs, "vocab": vocab, "pattern": pattern,
            "beats": [float(b) for b in beats], "downbeats": downbeats, "beat_pos": beat_pos,
            "tab": tab_notes}


def right_hand_pattern(notes, beats, beat_pos, bpb, threshold=0.4, subdiv=4):
    """The most common bar, in sixteenths: which slots the fingers (treble) and the
    thumb (bass, below G3) strike in at least `threshold` of the bars."""
    beats = np.asarray(beats)
    downs = [i for i, p in enumerate(beat_pos) if p == 1]
    n_slots = bpb * subdiv
    treble, bass = np.zeros(n_slots), np.zeros(n_slots)
    bars = 0
    for a, b in zip(downs, downs[1:]):
        if b - a != bpb:
            continue
        t0, t1 = beats[a], beats[b]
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
            "bass": [bool(x) for x in bass / bars >= threshold], "bars": bars, "subdiv": subdiv}


def _voicing_salience(bp, t0, t1, w_events=0.7):
    """Pitch evidence for picking a voicing: Basic Pitch's note events (duration x
    loudness) blended with the 75th percentile of its posteriorgram."""
    t = bp["times"]
    i0, i1 = np.searchsorted(t, [t0, t1])
    seg = bp["note"][i0:max(i1, i0 + 1)]
    post = np.percentile(seg, 75, axis=0) if len(seg) else np.zeros(88)
    ev = np.zeros(88)
    for n in bp["notes"]:
        ov = min(n["end"], t1) - max(n["start"], t0)
        if ov > 0.02 and 21 <= n["pitch"] <= 108:
            ev[n["pitch"] - 21] += ov * n["amp"]
    return ((1 - w_events) * post / max(post.max(), 1e-6)
            + w_events * ev / max(ev.max(), 1e-6))


def _bass_note(notes, t0, t1):
    """The bass: the lowest pitch that carries at least a quarter of the weight of
    the strongest low note (note events, so ghost pitches don't count)."""
    w = Counter()
    for n in notes:
        ov = min(n["end"], t1) - max(n["start"], t0)
        if ov > 0.02 and n["pitch"] < 60:
            w[n["pitch"]] += ov * n["amp"]
    if not w:
        return None
    top = max(w.values())
    return min(p for p, v in w.items() if v >= 0.25 * top)


def _lowest_pitch(sal88):
    s = np.clip(sal88, 0, None)
    if s.max() <= 0:
        return None
    strong = np.nonzero(s > 0.3 * s.max())[0]
    return int(strong[0] + 21) if len(strong) else None


def _merge_same(segs):
    out = []
    for s in segs:
        if out and out[-1]["root"] == s["root"] and out[-1]["quality"] == s["quality"] \
                and out[-1]["shape"] == s["shape"] and out[-1]["b1"] == s["b0"]:
            out[-1]["b1"] = s["b1"]
            out[-1]["end"] = s["end"]
            continue
        out.append(s)
    return out


def bench_view(res):
    """The fields the benchmark scores."""
    from bench import metrics
    meta = res["meta"]
    tonal = meta["tonality"]
    mode = "minor" if any(m in tonal["mode"] for m in ("Aeolian", "Dorian", "Phrygian", "Locrian")) else "major"
    return {
        "beats": res["beats"], "downbeats": res["downbeats"], "bpm": meta["bpm"],
        "meter": meta["beats_per_bar"], "meter_label": meta["meter"],
        "key": f"{PC[tonal['tonic']]} {mode}",
        "chords": [(s["start"], s["end"], metrics.harte(s["root"], s["quality"], s["bass"])) for s in res["segments"]],
        "shapes": [(s["start"], s["end"], s["shape"]) for s in res["segments"]],
        "notes": res["tab"],
        "seconds": sum(meta["timings"].values()),
    }
