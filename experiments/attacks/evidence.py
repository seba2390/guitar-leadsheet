"""Train diagnostics for extra isolated proposals, ringing pitches and attack strength."""
from collections import defaultdict
import multiprocessing as mp

import numpy as np

from benchmark import catalog, run, score, tabs
from leadsheet.guitar import resonance, tuningnet
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import features, pitch
from .probes import attack, augmented
from .replay import others, window
from .stems import clock


def ringing(sources):
    support = []
    for net, (_, rate) in zip(sources, resonance.VIEWS):
        frame = net["frame"]
        held = np.minimum(frame[:-rate // 2], frame[rate // 2:]).mean(0)
        support.append(np.pad(held / (held.sum() + 1e-8), (21, 19)))
    return np.sqrt(np.mean(support, 0)[resonance.WAYS]).sum(1)


def measure(song, summary):
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    root = run.folder(song.id)
    cents = int((root / "cents.txt").read_text())
    sub = clock(root, cents)
    scale = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    options = {k: str(v) for k, v in run.models(song).items()}
    result = score.view(run.analyze(song.id, dict(options, cache_pictures="1", hand_position="off")))
    alone = features.by_itself(sub / "alone.wav", sub)
    guitar = features.guitar_notes(sub / "guitar.wav", sub)["all"]
    band = features.whole_band(sub / "guitar.wav", sub)
    sources = (*alone, guitar, band)
    x = resonance.combine([resonance.pool(source, rate)
                           for source, (_, rate) in zip(sources, resonance.VIEWS, strict=True)])
    votes = resonance.evidence(x, tuningnet.load(options["tuning_ear"]))
    bonus = ringing(alone)
    for k in (0, 4, 12):
        best = resonance.GUITARS[resonance.steady(votes + k * bonus).argmax()]
        summary[f"tuning bonus {k}"].append(tuple(best.open) == score.opens(main))
    if tight < score.TIGHT:
        return
    raw, _ = chooser.heard_by_all(guitar, band, None)
    for name, notes in (("raw", raw), ("augmented", augmented(raw, alone))):
        est = window(tab, fit, [dict(n, start=n["start"] / scale) for n in notes])
        summary[name].append([len(score.match(fit, main.notes, est)) / len(main.notes), len(est) / len(main.notes)])
    est = window(tab, fit, result["notes"])
    own = {id(e) for _, e in score.match(fit, main.notes, est)}
    other = {id(e) for _, e in score.match(fit, others(tab), est)} - own
    role = np.array([2 if id(n) in own else 1 if id(n) in other else 0 for n in est])
    timed = [dict(n, start=n["start"] * scale) for n in est]
    isolated, wide = attack(timed, alone), attack(timed, (guitar, band))
    for name, mask in (("weak", isolated < .2), ("mismatch", (isolated < .12) & (wide > .6))):
        if mask.any():
            summary[name].append([mask.mean(), *(np.mean(role[mask] == k) for k in (2, 1, 0))])


if __name__ == "__main__":
    run._start(mp.Semaphore(1))
    summary = defaultdict(list)
    for song in catalog.train_songs():
        measure(song, summary)
    for name, values in summary.items():
        print(name, len(values), np.mean(values, axis=0))
