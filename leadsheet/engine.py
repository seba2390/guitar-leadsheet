"""The analysis: from a recording (and its guitar stem) to everything on the sheet.

    res = analyze_audio(mix_wav, guitar_wav, out_dir, title, options)

Stages: rhythm (beats, downbeats, meter, tempo) -> chord evidence per beat ->
joint chord decoding -> voicings -> key and mode -> tablature -> right hand.
The networks run once and are cached in `out_dir` (feat_*.npz), so re-running
with other options is quick.
"""
import platform
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import audioread
import numpy as np

from . import device
from .guitar import fingering, fretnet, shapes, tab, tuning, tuningfinder, voicing
from .harmony import chordnamer, chords, keyfinder, spelling, symbols
from .notes import notechooser
from .rhythm import meter
from .sound import features, pitch, separate

PC = symbols.PC_SHARP


def _opt(options, key, default, cast=str):
    v = (options or {}).get(key, default)
    if cast is bool and isinstance(v, str):
        return v.lower() in ("1", "true", "yes", "on")
    return cast(v)


def chord_params(options, separated=False):
    """The chord decoder's weights. `separated`: the guitar was split out of a band."""
    options = options or {}
    p = dict(chords.DEFAULT_PARAMS)
    # madmom's chord network hears the whole mix: worth more against notes from
    # guitar separated out of a band than against a guitar recorded alone
    p["w_crf"] = 1.0 if separated else 0.5
    if separated:
        # lv-chordia hears the whole band too; the separated guitar's notes are often
        # another instrument's
        p["w_lv"], p["w_notes"] = 4.0, 0.8
        # ... and a band's chords change less often than its notes suggest
        for k in ("change_down", "change_mid", "change_off"):
            p[k] *= 2.0
    for k, v in options.items():
        if k in p and k != "detail":
            p[k] = float(v)
    p["detail"] = options.get("detail", p["detail"])
    return p


def _ask_before_the_threads():
    """What libraries ask only once, by starting a program: which decoders there are (ffmpeg) and what processor this is
    (uname). On a Mac, a program started while other threads are doing sums can wait for them forever, and they for it."""
    audioread.available_backends()
    platform.processor()


def listen(mix, guitar, out, options, fresh=False, alone=None, clean=None):
    """Every network's output for a recording, each from its cache if it is there. They get their sound ready side
    by side and take turns on the graphics card."""
    dev = options.get("nn_device")
    _ask_before_the_threads()
    second = features.second_listener(mix, out, fresh, dev) if options.get("second", "on") != "off" else None
    with ThreadPoolExecutor() as pool:
        heard = SimpleNamespace(
            act=pool.submit(features.downbeat_activations, mix, out, fresh),
            beats=pool.submit(features.beat_this, mix, out, fresh, dev),
            crf=pool.submit(features.chord_potentials, mix, out, fresh, dev),
            lv=pool.submit(features.chord_network, mix, out, fresh),
            chroma=pool.submit(features.deep_chroma, guitar, out, fresh),
            keyp=pool.submit(features.key_probabilities, mix, out, fresh, dev),
            guitar=pool.submit(features.guitar_notes, guitar, out, fresh, dev, float(options.get("gn_onset", 0.4)), second))
        if options.get("notes", "chosen") != "merged":
            heard.band = pool.submit(features.whole_band, guitar, out, fresh, dev)
            if alone is not None:
                heard.alone = pool.submit(lambda: heard.band.result() and features.by_itself(alone, out, fresh, dev))
                if clean is not None:
                    heard.clean = pool.submit(lambda: heard.band.result() and features.by_itself(clean, out, fresh, dev, "clean"))
        if options.get("fretnet", "on") != "off":
            heard.fnet = pool.submit(features.fretnet, guitar, out, fresh, options.get("fn_device"))
    net = SimpleNamespace(band=None, alone=None, clean=None, fnet=None, second=second)
    for k, v in vars(heard).items():
        setattr(net, k, v.result())
    net.act = features.merge_beats(net.act, net.beats, float(options.get("w_beat_this", 0.5)))
    return net


def analyze_audio(mix: Path, guitar: Path, out: Path, title: str, options=None, progress=print):
    options = dict(options or {})
    fresh = _opt(options, "fresh", False, bool)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    t = time.time()

    progress("3/5 transcribing guitar notes")
    separated = Path(guitar).resolve() != Path(mix).resolve()
    cents = options.get("cents")
    original = guitar
    apart = alone = separate.alone(guitar) if separated else None
    clean = separate.clean(guitar) if separated and options.get("clean", "on") != "off" else None
    mix, guitar, out, slower, cents = pitch.in_tune(mix, guitar, out, None if cents is None else int(cents))
    if alone is not None and slower != 1.0:
        alone = pitch.retune(alone, out / "alone.wav", cents)
        clean = clean and pitch.retune(clean, out / "clean.wav", cents)
    net = listen(mix, guitar, out, options, fresh, alone, clean)
    act, crf, chroma, lv, keyp = net.act, net.crf, net.chroma, net.lv, net.keyp
    guitar_net, fnet = net.guitar, net.fnet
    notes = guitar_net["notes"]
    timings["networks"] = time.time() - t; t = time.time()
    duration = float(len(act) / 100.0)

    # ---- rhythm
    progress("4/5 naming chords and finding voicings")
    params = chord_params(options, separated)

    def decode(rh):
        """Chords on a beat grid in each bar phase; the tracker's phase unless the
        harmony says otherwise. -> (best, per-phase (total, changes, share on bar))."""
        beats = np.asarray(rh["beats"])
        intervals = chords.beat_intervals(beats, duration)
        scores, nscore, feats = chords.beat_evidence(intervals, crf, chroma, guitar_net, params, lv)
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
        return (rh, beats, intervals, feats, bpb) + best[1:] + (scores, nscore), phases

    rh = meter.track(act, options, out)
    grid, phases = decode(rh)
    # the beat level: on a guitar alone the tracker locks on to half or double the
    # beat a reader counts; a fitted chooser weighs those grids against each other.
    # Not for a beat heard in three (6/8, 12/8): doubling that loses the compound
    # meter. With a band the tracker knows better: the others are only told.
    model = meter.tempo_model()
    tempo_alts = [{"bpm": rh["bpm"], "meter": rh["meter"], "score": None}]
    if (model is not None and options.get("tempo_choice", "auto") != "off"
            and "min_bpm" not in options and "max_bpm" not in options and len(rh["beats"]) >= 8
            and rh["beat_unit"] == 4):
        def x_of(g, ph, ratio):
            return meter.grid_features(act, g[1], notes, ph, g[4], g[0]["bpm"], ratio)
        best_s = meter.grid_score(model, x_of(grid, phases, 1.0))
        tempo_alts[0]["score"] = round(best_s, 3)
        for ratio in model.get("ratios", meter.TEMPO_RATIOS):
            target = rh["bpm"] * ratio
            if not 30 <= target <= 320:
                continue
            rh2 = meter.track(act, {**options, "min_bpm": target * 0.9, "max_bpm": target * 1.1}, out)
            if len(rh2["beats"]) < 8:
                continue
            g2, ph2 = decode(rh2)
            s2 = meter.grid_score(model, x_of(g2, ph2, ratio))
            tempo_alts.append({"bpm": rh2["bpm"], "meter": rh2["meter"], "score": round(s2, 3)})
            if s2 > best_s and not separated:
                best_s, grid = s2, g2
    rh, beats, intervals, feats, bpb, phase, beat_pos, path, scores, nscore = grid
    faint = for_tuning = notes
    asked = tuning.asked(options)
    held = None
    if net.band is not None:  # the chords and the tempo were found with the notes that are surest; the tab gets those a player would write
        choose = lambda second, alone: notechooser.choose(guitar_net["all"], net.band, second, beats, beat_pos, alone,
                                                          options.get("note_model"), notechooser.HINT)
        faint = choose(net.second, net.clean or net.alone)  # all else learned from, and hears, the guitar as Demucs parts it
        notes = [n for n in faint if n["conf"] > float(options.get("keep_notes", notechooser.KEEP))]
        if net.alone is not None and asked == (None, None) and options.get("tuning_ear") != "off":
            from .guitar import resonance, tuningnet
            trained = tuningnet.load(options.get("tuning_ear") or tuningnet.WEIGHTS)
            if isinstance(trained, np.ndarray):
                held = resonance.listen(net.alone, guitar_net["all"], net.band, trained)
        if held is None and None in asked:
            for_tuning = choose(None, None)  # the fallback finder learned from the plainer notes
    w_rep = float(options.get("w_rep", 0.5))
    if w_rep and len(beats) > 16:  # once the bars are settled: what the same place says in the other verses
        scores, nscore = chords.pooled(scores, nscore, w_rep)
        path = chords.viterbi(scores, nscore, beat_pos, bpb, params)
    rules_path = path  # what the key is found from
    named = options.get("chord_names", "learned") != "rules" and len(beats) > 16
    if named:
        heard = chordnamer.hear(intervals, net, scores, nscore)
        path = chordnamer.name(heard, beat_pos, bpb, options.get("chord_model"))
    timings["chords"] = time.time() - t; t = time.time()

    segs = chords.segments_from_path(path, intervals)
    segs = [s for s in segs if s["root"] is not None]
    # ---- the guitar: from here on `by` is taken off the pitches to choose strings, frets and shapes
    # (see `tuning`), and put back on what comes out
    cache = _opt(options, "cache_pictures", False, bool) and not fresh
    if held is None:
        low = separate.low_end(original) if separated and None in asked else None
        deep = low and (*low, slower)
        if options.get("tuning_ear") == "off" or None not in asked:
            held = tuningfinder.find(for_tuning, deep, options.get("tuning_model"), *asked)
        else:
            from .guitar import tuningnet
            held = tuningnet.find(for_tuning, deep, apart, alone or guitar, options.get("tuning_ear"), options.get("tuning_model"),
                                  *asked, options.get("nn_device"), out / "tuning_pictures.npz" if cache else None)
    by, strings = held.by, held.strings
    fretted, frets = held.fretted(notes), held.frets(fnet["frets"]) if fnet is not None else None
    if options.get("clues") == "strings":
        # The string reader needs the pre-placement notes, not chord diagrams or the finished sheet.
        heard = held.sounding(fretted) if frets is not None else []
        for n, note in zip(heard, fretted):
            n["heard"] = fretnet.string_costs(note, frets, strings)
            n["start"] /= slower
            n["end"] /= slower
        return {"heard": heard, "meta": {"open": list(held.open), "capo": held.capo, "cents_off": cents}}
    ringing = {**guitar_net, "note": held.heard(guitar_net["note"]), "onset": held.heard(guitar_net["onset"])}
    # ---- every note on a string, where FretNet hears it (without it: after the
    # chords, by what the hand can reach)
    tab_params = {k[4:]: float(v) for k, v in options.items() if k.startswith("tab_")}
    tab_notes = by_ear = hand_costs = None
    if fnet is not None:
        costs = _string_costs(fretted, frets, options, strings) if notes else None
        if notes and options.get("string_model") != "off" and (alone is not None or not separated):
            from .guitar import stringnet
            heard = stringnet.listen(notes, costs, held, alone or guitar, options.get("string_model") or stringnet.WEIGHTS,
                                     float(options.get("string_share", .5)), float(options.get("string_evidence", 0)),
                                     options.get("nn_device"), out / "string_pictures.npz" if cache else None)
            if net.alone is not None and _opt(options, "hand_position", False, bool):
                hand_costs = heard  # wait for the diagrams; they learned from the other placement
            else:
                by_ear = tab.place(fretted, heard, strings)
        tab_notes = tab.place(fretted, costs, strings) if notes else []
    # ---- segment-level quality + voicing (jointly, so symbol and diagram agree)
    allowed = chords._allowed(params["detail"])
    cand_list = []
    played, placed = _sounding(fretted), _sounding(tab_notes or [])
    for s in segs:
        here = played(s["start"], s["end"])
        sal = np.mean([feats[i]["sal"] * (intervals[i, 1] - intervals[i, 0]) for i in range(s["b0"], s["b1"])], axis=0)
        pc, bass, _ = chords.fold(sal)
        s["pc"] = pc
        s["bass_pc"] = int(np.argmax(bass)) if bass.sum() > 0 else s["root"]
        ev = shapes.evidence_vector(_voicing_salience({**ringing, "notes": here}, s["start"], s["end"],
                                                      float(options.get("events_weight", 0.7))),
                                    float(options.get("deharm", 0.0)))
        s["evidence"] = ev
        lowp = _bass_note(here, s["start"], s["end"])
        # the pitches the note events pick out: a shape playing exactly these wins ties
        heard = shapes.heard_pitches(here, s["start"], s["end"])
        fll = None
        w_fret = float(options.get("w_fret", 0.1))
        if fnet is not None:  # which fret FretNet hears on each string
            pr = fretnet.shape_probs(frets, s["start"], s["end"])
            if pr is not None:
                fll = shapes.fret_loglik(pr, float(options.get("fn_played", 0.2)))
            w_strings = float(options.get("w_strings", 0.6))
            if fll is not None and w_strings:  # ... and the notes themselves, on their strings
                fll = fll + w_strings / max(w_fret, 1e-6) * shapes.fret_loglik(
                    fretnet.shape_from_notes(placed(s["start"], s["end"]), s["start"], s["end"]),
                    float(options.get("str_played", 0.2)))
        # roots to try: the decoder's, plus the two the segment's notes like best
        tmpl = chords.template_scores(pc, params) + params["w_prior"] * chords.PRIOR[None, :]
        triads, sevenths, _ = chords.lv_scores(lv, s["start"], s["end"])
        # what the whole band plays: a guitar on root and fifth, or on the riff, does
        # not make the chord a power chord, or another chord
        tmpl = tmpl + float(options.get("seg_lv3", 2.0 if separated else 0.0)) * triads
        tmpl[:, chords.FAM_OF == chords.FAMILIES.index("5")] -= float(options.get("no_five", 0.8 if separated else 0.0))
        tmpl[:, ~allowed] = -1e9
        by_root = tmpl.max(axis=1)
        others = [int(r) for r in np.argsort(-by_root) if r != s["root"]][:int(options.get("alt_roots", 0 if named else 2))]
        ids, scs, roots = [], [], []
        lock = options.get("fn_lock", "auto")
        fn_lock = lock == "on" or (lock == "auto" and Path(guitar).resolve() != Path(mix).resolve())
        for r in [s["root"]] + others:
            t_scores = tmpl[r]
            t_scores = t_scores + float(options.get("seg_lv7", 1.0)) * sevenths[r]
            bonus = 0.6 * (t_scores - t_scores.max()) - float(options.get("plain", 1.0)) * chords.FANCY
            if r == s["root"]:
                if named:  # shapes that spell the name it was given
                    bonus[chordnamer.KIND != chordnamer.NAMES.index(s["quality"])] -= float(options.get("w_name", 1.0))
                else:  # the decoder's family for this segment
                    bonus[chords.FAM_OF != chords.FAMILIES.index(s["quality"])] -= 0.5
                bonus += float(options.get("root_bonus", 0.6))
            else:
                bonus += 0.6 * (by_root[r] - by_root[s["root"]]) - 0.2
            kw = dict(allowed_q=allowed, q_bonus=bonus, bass_pitch=lowp,
                      tau=float(options.get("tau", 0.35)), miss=float(options.get("miss", 0.9)), top=15,
                      heard=heard, heard_bonus=float(options.get("heard", 0.6)), strings=strings)
            idx, sc = shapes.candidates(ev, (r - by) % 12, **kw)
            if fll is not None and len(idx):
                # FretNet chooses among this root's shapes; the root itself is
                # still decided by the scores without it (below), as FretNet
                # hears guitar separated from a band less well
                idx_f, sc_f = shapes.candidates(ev, (r - by) % 12, fret_ll=fll, w_fret=w_fret, top=60,
                                                **{k: v for k, v in kw.items() if k != "top"})
                # ... and, on guitar separated from a band (which it hears less
                # well), only among the shapes that spell the same chord
                q0 = shapes.quality_of(int(idx[int(np.argmax(sc))]), (r - by) % 12, strings)
                same = np.array([shapes.quality_of(int(i), (r - by) % 12, strings) == q0 or not fn_lock for i in idx_f], bool)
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
    pool = float(options.get("pool", 0.3))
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
        s["pitches"] = [p + by for p in shapes.pitches_of(idx, strings)]
        q, name = shapes.quality_of(idx, (s["root"] - by) % 12, strings), s["quality"]
        if named and name != "other" and (q is None or chordnamer.NAMES[chordnamer.KIND[chords.QNAMES.index(q)]] != name):
            # the shape adds or leaves out a note: the name stays, without its seventh where those aren't wanted
            q = name if allowed[chords.QNAMES.index(name)] else name[:-1].replace("maj", "")
        s["quality"] = q if q is not None else chords.PLAIN.get(s["quality"], "")
        s["bass"] = min(s["pitches"]) % 12
        if named and (s["bass"] - s["root"]) % 12 not in chords.QUALITIES[s["quality"]][0]:
            s["bass"] = s["root"]  # the lowest note of the shape: as a slash chord it was right one time in five
    segs = _merge_same(segs)
    # the names stay; the shape is the one the guitarist seems to hold
    model = Path(options.get("shape_model") or voicing.WEIGHTS)
    if tab_notes and segs and options.get("voicing", "learned") != "library" and (model.exists() or "clues" in options):
        under = [{**s, "root": (s["root"] - by) % 12} for s in segs]
        sound = [fretnet.shape_probs(frets, s["start"], s["end"]) for s in segs]
        sound = sound if all(p is not None for p in sound) else None
        if "clues" in options:  # for models.voicing
            clues = voicing.clues(under, tab_notes, ringing, sound, strings)
        else:
            surer = [n for n in tab_notes if n.get("conf", 1) > notechooser.SURER]
            chosen = voicing.choose(under, surer, held.fretted(faint), ringing, sound, voicing.load(model),
                                    agree=float(options.get("w_agree", voicing.AGREE)), strings=strings)
            for s, shape in zip(segs, chosen):
                s["shape"], s["pitches"] = shape, [p + f for p, f in zip(held.open, shape) if f is not None]
    timings["voicings"] = time.time() - t; t = time.time()

    for s in segs:
        s["beats"] = s["b1"] - s["b0"]

    # ---- tablature (every note, on a string)
    if tab_notes is None:
        tab_notes = tab.assign(fretted, segs, beats, tab_params, strings=strings) if notes else []
    if hand_costs is not None:
        adjusted = tab.follow(fretted, hand_costs, strings, segs, notechooser.attacks(notes, net.alone))
        by_ear = tab.place(fretted, adjusted, strings)
    tab_notes = held.sounding(by_ear or tab_notes)
    timings["tab"] = time.time() - t; t = time.time()

    # ---- bars: number 1 is where the music starts, on the sheet, in the tab and in the app
    bar1, pickup = first_bar(beats, beat_pos, bpb, segs, tab_notes)
    for s in segs:
        s["bar"] = (s["b0"] - bar1) // bpb + 1
        s["beat_in_bar"] = (s["b0"] - bar1) % bpb + 1

    # ---- key and mode
    found = None
    if options.get("key", "learned") != "rules":
        basis = [{**s, "quality": chords.PLAIN[s["quality"]], "bass": s["root"], "beats": s["b1"] - s["b0"],
                  "bar": (s["b0"] - bar1) // bpb + 1, "beat_in_bar": (s["b0"] - bar1) % bpb + 1}
                 for s in chords.segments_from_path(rules_path, intervals) if s["root"] is not None]
        found = keyfinder.find(basis, keyp, guitar_net["note"].mean(0), options.get("key_weights"))
    tonal = symbols.tonality_v2(segs, keyp, found)
    key = spelling.key_fifths(tonal["scale_major"])
    for s in segs:
        s["chord"] = symbols.label(s["root"], s["quality"], s["bass"], key)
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

    pattern = right_hand_pattern(notes, list(beats), beat_pos, bpb,
                                 subdiv=3 if rh["beat_unit"] == 8 else 4) if notes else None

    downbeats = [float(beats[i]) for i, p in enumerate(beat_pos) if p == 1]
    meta = {"title": title, "key": f"{tonal['tonic_name']} {tonal['mode']}", "tonality": tonal,
            "bpm": rh["bpm"], "tempo_alternatives": tempo_alts, "beats_per_bar": bpb, "meter": rh["meter"],
            "beat_unit": rh["beat_unit"], "swing": rh.get("swing"), "feel": rh.get("feel", "straight"),
            "bar1_beat": bar1, "pickup_beats": pickup,
            "open": list(held.open), "capo": held.capo, "tuning": held.letters, "tuning_name": held.name,
            "downbeat_shift_beats": (phase - rh["first_downbeat"]) % bpb,
            "duration": duration, "cents_off": cents, "engine": "v2", "options": options, "timings": timings}
    for s in segs:
        for k in ("pc", "evidence", "b1"):
            s.pop(k, None)
        s["bass_pc"] = int(s["bass_pc"])
    more = {}
    if "clues" in options and fnet is not None and notes:  # for the trainers
        more = {"heard": held.sounding(fretted), **({"clues": clues} if tab_notes and segs else {})}
    return pitch.original_times({**more, "meta": meta, "segments": segs, "vocab": vocab, "pattern": pattern,
                                 "beats": [float(b) for b in beats], "downbeats": downbeats,
                                 "beat_pos": beat_pos, "tab": tab_notes}, slower)


def first_bar(beats, beat_pos, bpb, segs, tab_notes):
    """(the beat that starts bar 1, how many beats of pickup come before it). Music
    that starts in the second half of a bar is a pickup to the next one."""
    starts = [s["b0"] for s in segs[:1]]
    if tab_notes and len(beats):
        t = min(n["start"] for n in tab_notes)
        starts.append(max(int(np.searchsorted(beats, t + 0.05)) - 1, 0))
    if not starts:
        return 0, 0
    b = min(starts)
    down = b - (beat_pos[b] - 1)
    left = bpb - (b - down)
    return (down + bpb, left) if left <= bpb // 2 else (down, 0)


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


def _sounding(notes):
    """A function that gives the notes sounding between two times, in their order."""
    starts, ends = (np.array([n[k] for n in notes]) for k in ("start", "end"))
    return lambda t0, t1: [notes[i] for i in np.flatnonzero((starts < t1) & (ends > t0))]


def _voicing_salience(bp, t0, t1, w_events=0.7):
    """Pitch evidence for picking a voicing: the note events (duration x
    loudness) blended with the 75th percentile of the note probabilities."""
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


def _string_costs(notes, frets, options, strings):
    """What each string costs for each note: how it sounds (FretNet) and where guitarists play such notes
    (fingering; another model of it with "hand_model", a file)."""
    heard = np.array([fretnet.string_costs(n, frets, strings) for n in notes])
    if "clues" in options:  # for models.fingering
        for n, costs in zip(notes, heard):
            n["heard"] = costs
    net = Path(options.get("hand_model") or fingering.WEIGHTS)
    if not net.exists():
        return heard
    return device.anywhere(lambda device: fingering.string_costs(notes, fingering.load(net, device), heard, strings),
                              options.get("nn_device"))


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
