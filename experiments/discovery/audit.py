"""Look for contradictions and independent acoustic support on aligned whole train songs."""
from collections import Counter, defaultdict
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmark import run, score, tabs
from experiments.attacks.replay import others, window
from experiments.attribution.audio import paths, read, roster
from experiments.attribution.replay import ROOT
from leadsheet.sound import pitch
from .practice import down, RATE


def conflicts(track):
    opens = score.opens(track)
    seen, dup, clashes, tuning = {}, 0, 0, 0
    for n in track.notes:
        key = (n.start, n.string)
        if key in seen:
            dup += seen[key] == n.fret
            clashes += seen[key] != n.fret
        seen[key] = n.fret
        tuning += not (0 <= n.string < len(opens) and opens[n.string]+n.fret == n.midi)
    return Counter(labels=len(track.notes), duplicate=dup, clash=clashes, inconsistent=tuning)


def nearby(notes, fit, end=False):
    by_pitch = defaultdict(list)
    for n in notes:
        by_pitch[n.midi].append(fit(n.end if end else n.start))
    return lambda t, p, radius: any(abs(u-t) <= radius for u in by_pitch[p])


def support(x, t, p):
    """At least two stable partials rising over the lead-in and both adjacent sidebands."""
    win = torch.hann_window(1536, device=x.device)
    offset = torch.tensor([-.12, -.07, -.02, .03, .08, .13], device=x.device)
    frame = (offset*RATE).round().long()[:, None] + torch.arange(-768, 768, device=x.device)
    samples = (t*RATE).round().long()[:, None, None] + frame
    z = torch.fft.rfft(x[:, samples.clamp(0, x.shape[-1]-1)] * win, 4096).abs().mean(0)
    f = 440 * 2**((p-69)/12) * 4096/RATE
    bins = f[:, None] * torch.arange(1, 7, device=x.device)
    def energy(b):
        ix = b.round().long()[:, None].expand(-1, len(offset), -1)
        return z.gather(2, ix.clamp(0, 2048))
    peak = torch.stack([energy(bins + j) for j in [-1, 0, 1]]).amax(0)
    side = (energy(bins - 7) + energy(bins + 7)) / 2
    floor = z.amax((1, 2))[:, None, None] * .015 + 1.e-6
    above = (peak > 2 * side + floor) & (peak > 1.8 * peak[:, :2].mean(1, keepdim=True) + floor)
    stable = (above[:, 2:-1] & above[:, 3:]).any(1) & (bins < 2040)
    return (stable.sum(1) >= 2) & stable[:, :2].any(1)


def copied(x, times):
    """Find remote copies by spectral context, then verify the waveform and center."""
    # At 4 kHz require the same waveform across 1.6 s and the 200 ms attack region.
    hop = 400
    wave = F.avg_pool1d(x.mean(0)[None, None], 4, 4).flatten()
    frame = wave.unfold(0, hop, hop)
    spectrum = torch.fft.rfft(frame * torch.hann_window(hop, device=x.device)).abs()[:, 4:164]
    desc = F.normalize((spectrum.sqrt() - spectrum.sqrt().mean(0)).unfold(0, 16, 1).flatten(1))
    out = []
    for t in times.split(160):
        start = (t*4000).round().long()-3200
        q = (start/hop).round().long().clamp(0, len(desc)-1)
        sim = desc[q] @ desc.T
        sim[(q[:, None]-torch.arange(len(desc), device=x.device)).abs() < 60] = -1
        best = sim.topk(3).indices
        a = start[:, None] + torch.arange(6400, device=x.device)
        b = best[..., None]*hop - 500 + torch.arange(7400, device=x.device)
        src = wave[a.clamp(0, len(wave)-1)]
        other = wave[b.clamp(0, len(wave)-1)]
        fft = torch.fft.rfft
        cc = torch.fft.irfft(fft(other, 8192) * fft(src, 8192)[:, None].conj(), 8192)[..., :1001]
        delta = cc.argmax(-1)
        aligned = other.gather(2, delta[..., None]+torch.arange(6400, device=x.device))
        center = slice(3000, 3800)
        full = F.cosine_similarity(aligned, src[:, None], dim=-1)
        local = F.cosine_similarity(aligned[..., center], src[:, None, center], dim=-1)
        quality, j = torch.minimum(full, local).max(-1)
        target = (best * hop + delta - 500 + 3200).gather(1, j[:, None]).flatten()/4000
        out.append(torch.stack([quality, target], 1))
    return torch.cat(out).cpu().numpy()


def audit(song, counts, rates):
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return
    _, path, _, _, cents = paths(song)
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    x = torch.tensor(down(read(path)), device="cuda")
    track = tabs.main_guitar(tab)
    counts.update(conflicts(track))
    ref, all_parts = track.notes, others(tab)
    est = window(tab, fit, json.loads((ROOT / "first" / (song.id + ".json")).read_text())["notes"])
    pairs = score.match(fit, ref, est)
    own, matched = {id(e) for _, e in pairs}, {id(n) for n, _ in pairs}
    any_part = {id(e) for _, e in score.match(fit, all_parts, est)}
    near, release = nearby(all_parts, fit), nearby(all_parts, fit, True)
    main = nearby(ref, fit)
    rows = []
    for e in est:
        t, p = e["start"], e["pitch"]
        if id(e) in own:
            cohort = "hit"
        elif id(e) in any_part:
            cohort = "other"
        else:
            counts["extra"] += 1
            ambiguous = near(t, p, .2) or release(t, p, .12) or any(
                near(t, p+d, .12) for d in (-24, -19, -12, 12, 19, 24))
            cohort = "nearby" if ambiguous else "unexplained"
        rows.append((t, p, cohort))
    for n in ref:
        if id(n) not in matched:
            rows.append((fit(n.start), n.midi, "miss"))
    # Same time, adjacent absent pitch. Same pitch, absent at a nearby time.
    samples = []
    for i, (t, p, group) in enumerate(rows):
        if not fit(0)+.7 < t < fit(tab.duration)-.7:
            continue
        off = next((p+d for d in (1, -1, 2, -2) if not near(t, p+d, .2)), None)
        later = next((t+d for d in (.47, -.47, .63, -.63) if not near(t+d, p, .2)), None)
        if off is not None and later is not None:
            samples.append((t, p, off, later, group))
    def tensor(v):
        return torch.as_tensor(np.asarray(v), device=x.device, dtype=torch.float)
    t, p, off, later, groups = zip(*samples)
    times = tensor([t, t, later]).flatten()*speed
    keys = tensor([p, off, p]).flatten() + (cents/100 if speed == 1 else 0)
    ok = torch.cat([support(x, a, b) for a, b in zip(times.split(512), keys.split(512))])
    values = ok.view(3, -1).T.cpu().numpy()
    for g in sorted(set(groups)):
        v = values[np.array(groups) == g]
        rates[g].append(v.mean(0))
        counts[g+"_tested"] += len(v)
        counts[g+"_supported"] += int(v[:, 0].sum())
    # Search *all* main annotations for a conflicting waveform copy, independently of predictions.
    times = tensor([fit(n.start) for n in ref])*speed
    for n, (quality, target) in zip(ref, copied(x, times)):
        target /= speed
        if not fit(0.)+.8 < target < fit(tab.duration)-.8:
            continue
        for threshold in (.90, .98):
            if quality < threshold:
                continue
            prefix = str(threshold)
            counts[prefix+"_copies"] += 1
            if not main(target, n.midi, .15):
                counts[prefix+"_missing_main"] += 1
                counts[prefix+"_missing_any"] += int(not near(target, n.midi, .15))
                counts[prefix+"_emitted"] += int(any(e["pitch"] == n.midi and abs(e["start"]-target) <= .1
                                                      and id(e) not in own | any_part for e in est))


if __name__ == "__main__":
    start = perf_counter()
    rates, total = defaultdict(list), Counter()
    songs = Counter()
    for song in roster():
        counts = Counter()
        audit(song, counts, rates)
        total.update(counts)
        songs.update(k for k, v in counts.items() if v)
    print(total, songs)
    for k, v in rates.items():
        print(k, len(v), np.round(np.mean(v, 0)*100, 2))
    print("seconds", perf_counter()-start, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
