"""madmom's bar tracker, solved much faster.

DBNDownBeatTrackingProcessor finds the best path through states (beat of the bar, tempo, place in the
beat), one step a frame. But nothing is decided within a beat: from its first frame on, a beat at one
tempo goes to its end. So only the beats' first frames need a decision here, and what a beat adds up to
in between is a difference of two running sums. The path is the same one, without a table of every
state at every frame.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


def beats(act, bars, min_bpm, max_bpm, fps=100):
    """What DBNDownBeatTrackingProcessor gives for these bar lengths: [[time, beat of the bar], ...]."""
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    tracker = DBNDownBeatTrackingProcessor(beats_per_bar=bars, fps=fps, min_bpm=min_bpm, max_bpm=max_bpm)
    for hmm in tracker.hmms:
        hmm.viterbi = lambda act, hmm=hmm: best_path(hmm.transition_model.state_space, hmm.observation_model, act)
    with ThreadPoolExecutor() as pool:  # one bar length each
        tracker.map = pool.map
        return tracker(act)


def best_path(space, heard, act, tempo_change=100.0):
    """(the state at each frame, the path's log probability): HiddenMarkovModel.viterbi for a BarStateSpace
    whose observation model points at the beat's part of each beat."""
    from madmom.features.beats_hmm import exponential_transition
    first = np.stack(space.first_states)  # beat of the bar x tempo
    length = space.state_intervals[first[0]]
    part = np.add.reduceat(heard.pointers > 0, first.ravel()).reshape(first.shape)  # frames that count as the beat
    with np.errstate(divide="ignore"):
        change = np.log(exponential_transition(length, length, tempo_change))  # from tempo x to tempo
        densities = np.maximum(heard.log_densities(act), np.log(np.finfo(float).tiny))
    sums = np.concatenate([np.zeros((1, 3)), np.cumsum(densities, 0)]).T.copy()
    return _search(sums, length.astype(np.int64), part.astype(np.int64), first.astype(np.int64), change,
                   -np.log(space.num_states))


@njit(nogil=True, cache=True)
def _run(sums, kind, part, place, start, end):
    """What the frames start...end - 1 add when the beat is at `place` in the first of them."""
    turn = min(max(start + part - place, start), end)  # from here on they are past the beat's part
    return sums[kind, turn] - sums[kind, start] + sums[0, end] - sums[0, turn]


@njit(nogil=True, cache=True)
def _search(sums, length, part, first, change, begin):
    frames, (bar, tempi) = sums.shape[1] - 1, first.shape
    keep = length.max() + 1
    began = np.empty((keep, bar, tempi))  # the best path to a beat's first frame, for the last `keep` frames
    came = np.empty((frames, bar, tempi), np.uint8)  # ... and the tempo of the beat before
    ended = np.empty(tempi)
    below, above = np.empty((tempi, tempi)), np.empty((tempi, tempi))  # the best change from this tempo on out
    for i in range(tempi):
        for j in range(tempi):
            below[i, j] = max(change[j, i], below[i, j - 1] if j else -np.inf)
        for j in range(tempi - 1, -1, -1):
            above[i, j] = max(change[j, i], above[i, j + 1] if j < tempi - 1 else -np.inf)
    for t in range(frames):
        for b in range(bar):
            before = b - 1 if b else bar - 1
            kind = 1 if before else 2
            top = -np.inf
            for j in range(tempi):
                s = t - length[j]
                if t == 0:
                    ended[j] = begin
                elif s >= 0:
                    ended[j] = began[s % keep, before, j] + _run(sums, kind, part[before, j], 1, s + 1, t)
                else:  # it was under way when the song began
                    ended[j] = begin + _run(sums, kind, part[before, j], -s, 0, t)
                top = max(top, ended[j])
            here = 1 if b else 2
            now = sums[here, t + 1] - sums[here, t]
            for i in range(tempi):
                best, which = ended[i] + change[i, i], i
                j = i - 1  # tempos near this one first: the others soon can't win any more
                while j >= 0 and top + below[i, j] >= best:
                    v = ended[j] + change[j, i]
                    if v >= best:
                        best, which = v, j
                    j -= 1
                j = i + 1
                while j < tempi and top + above[i, j] >= best:
                    v = ended[j] + change[j, i]
                    if v > best:
                        best, which = v, j
                    j += 1
                began[t % keep, b, i] = best + now
                came[t, b, i] = which
    # the best state to end in, then back from beat to beat
    best, b, i, place = -np.inf, 0, 0, 0
    for beat in range(bar):
        kind = 1 if beat else 2
        for j in range(tempi):
            for p in range(length[j]):
                s = frames - 1 - p
                if s >= 0:
                    v = began[s % keep, beat, j] + _run(sums, kind, part[beat, j], 1, s + 1, frames)
                else:
                    v = begin + _run(sums, kind, part[beat, j], -s, 0, frames)
                if v > best:
                    best, b, i, place = v, beat, j, p
    path = np.empty(frames, np.uint32)
    t = frames - 1
    while True:
        while place >= 0 and t >= 0:
            path[t] = first[b, i] + place
            t -= 1
            place -= 1
        if t < 0:
            return path, best
        i = came[t + 1, b, i]
        b = b - 1 if b else bar - 1
        place = length[i] - 1
