# New rules to try

Rules for choosing the string and fret, found by comparing our choice with the tabs, on train songs with the tab's own
notes and tuning, by models that never saw the artist.

**Rules 1 and 2 are in the engine** (`leadsheet/guitar/tab.py`). There they give less than on their own, as it already places
each chord in one hand: 81.0% -> 81.5% on the tabs' notes. On the recordings of the 26 validation songs: notes on the right
string 80.4% -> 80.7% (6 songs), right string and fret in any tuning 53.1% -> 53.3% (22 songs), exact chord shape in any
tuning 13.6% -> 13.5%, the rest the same.

## 1. A repeated chord stays in one place

When the same chord (the same 3 to 6 pitches) comes back in a song, play it in the same place every time: the one
that costs least over all its returns.

- **Why:** in the tabs a repeated chord is in its usual place 99% of the time.
- **Result:** notes on the right string 82.5% -> 83.0% (120 songs). Fixes 0.7 points, breaks 0.3. 32 songs up, 12 down.
- **Limit:** where the place chosen is wrong, it is now wrong every time.

## 2. Chords in a row stay on the same strings

When pairs or chords with the same number of notes follow each other within 4 seconds, prefer to play them on the same
strings: the shape moves along the neck instead of jumping to other strings. Changing strings costs 1 to 2 (in the
network's own costs).

- **Why:** in the tabs the next, different chord of 3 or more notes is on the same strings 71% of the time, in ours
  55%. For pairs it is 64% and 52%.
- **Result:** on top of rule 1, 81.35% -> 82.20% (151 songs). Fixes 1.06 points, breaks 0.20.
  Rules 1 and 2 together: 81.0% -> 82.2%, 48 songs up, 17 down.
- **Limit:** most of the gain comes from a few songs (without the five that gain most it is +0.14), and +0.37 of it
  comes from choosing the chords of a run together, not from the habit itself.

## Tried, doesn't help

- A single note stays on the string it has in the chord beside it: no change. We already do it more often than the tabs (91% against 84%).
- No open strings while the hand is high on the neck (fret 5 or 7 and up): breaks more than it fixes.
- One finger shape for a riff that comes back at another pitch: breaks even.
- The hand moves as little as possible, or starts from where it was before: no change.
- Guessing from the notes that a whole song is played high, and moving it there: no change on artists it wasn't picked on (-0.02).
- A riff that comes back stays in one place: breaks even (tabs do it 99.6% of the time, we already do it 98.0%).
- Picked chords, one string for each note: no change. We already leap to another string about as often as the tabs.
- Single notes no more than three frets from the one before: +0.1, too little for a rule of its own.
