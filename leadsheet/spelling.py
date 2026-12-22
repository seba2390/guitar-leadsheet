"""Note names as a musician would write them in the key.

Names live on the line of fifths (... Bb=-2, F=-1, C=0, G=1, ... F#=6 ...). Notes
of the scale take the scale's names. Others follow the chord they belong to (the
third of D7 is F#, also in G minor), and failing that the usual choice in the key:
b3 and b7 lowered, #1, #4 and #5 raised.
"""
# semitones above the major tonic -> steps along the line of fifths
SCALE = {0: 0, 2: 2, 4: 4, 5: -1, 7: 1, 9: 3, 11: 5}
CHROMATIC = {1: 7, 3: -3, 6: 6, 8: 8, 10: -2}
CHROMATIC_MAJOR_ROOT = {1: -5, 3: -3, 6: 6, 8: -4, 10: -2}  # bII, bIII, bVI, bVII chords
INTERVAL = {0: 0, 1: -5, 2: 2, 3: -3, 4: 4, 5: -1, 6: -6, 7: 1, 8: -4, 9: 3, 10: -2, 11: 5}
FLAT_KEYS = {5, 10, 3, 8, 1, 6}


def key_fifths(scale_major):
    """Where a major scale sits on the line of fifths: C 0, G 1, F -1, Gb -6."""
    k = scale_major * 7 % 12
    return k - 12 if scale_major % 12 in FLAT_KEYS else k


def _parts(k):
    return "FCGDAEB"[(k + 1) % 7], (k + 1) // 7


def _simple(k, plain=False):
    """The same pitch without a double accidental (and, if `plain`, without Cb, E#, ...)."""
    letter, acc = _parts(k)
    if abs(acc) > 1 or (plain and letter + "#b"[acc < 0] * abs(acc) in ("Cb", "Fb", "E#", "B#")):
        return k - 12 if acc > 0 else k + 12
    return k


def _minorish(quality):
    return quality.startswith(("m", "dim")) and not quality.startswith("maj")


def root_fifths(pc, quality, key):
    """A chord root's place on the line of fifths in the key."""
    rel = (pc - key * 7) % 12
    table = SCALE if rel in SCALE else CHROMATIC if _minorish(quality) else CHROMATIC_MAJOR_ROOT
    return _simple(key + table[rel], plain=True)


def note_fifths(pc, key, chord=None):
    """A note's place on the line of fifths; `chord` is (root pc, quality, intervals)."""
    rel = (pc - key * 7) % 12
    if rel in SCALE:
        return key + SCALE[rel]
    if chord is not None:
        root, quality, intervals = chord
        iv = (pc - root) % 12
        if iv in intervals:
            step = INTERVAL[iv]
            if iv == 6 and ("#11" in quality or 7 in intervals):
                step = 6
            elif iv == 8 and ("aug" in quality or "#5" in quality):
                step = 8
            return _simple(root_fifths(root, quality, key) + step)
    return _simple(key + CHROMATIC[rel])


def name(k):
    letter, acc = _parts(k)
    return letter + ("#" * acc if acc > 0 else "b" * -acc)


def chord_name(root, quality, key):
    return name(root_fifths(root, quality, key))


def ly_name(k):
    letter, acc = _parts(k)
    return letter.lower() + ("is" * acc if acc > 0 else "es" * -acc)


def ly_pitch(midi, k):
    """A MIDI pitch spelled at `k`, in LilyPond's absolute octaves."""
    acc = _parts(k)[1]
    octave = (midi - acc) // 12 - 4  # of the letter: B# belongs to the octave below
    return ly_name(k) + ("'" * octave if octave > 0 else "," * -octave)
