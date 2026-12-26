# Decisions

Newest first. Each: what, why, and what would change it.

## 26 December 2026

**The app now uses the [49-song fit](../../experiments/expanded/README.md#after-retraining).**
Of 41 train songs and 102 passage guitars, 137 lessons supplied real clips.
The listeners also used 1,600 practice songs. String went from 63.0 to 64.4
and string and fret from 48.8 to 52.2 with all models changed together.

**The previous fit learned only from what passed the checklist**: 37 train songs and 24 guitars that passed by passages, besides
GuitarSet, computed notes, practice songs and SynthTab. The trade, on 43 songs and with all of the app's models replaced at once: string 61.3 to 56.8,
string and fret 56.5 to 47.7 ([numbers](../../experiments/expanded/README.md)). The older ones had learned from songs that failed the checklist, so
their scores may flatter them. More admitted songs and passages are the way back up.

**Practice songs teach the listeners again.** `fast48` and `even` learned with 1,597 of them, over the bands of admitted train songs. This replaces
yesterday's "No more practice songs for the listeners", which was decided with 100 songs; with so few left they gave the string 0.8 in the engine, together
with other changes.

**The old weights are gone**: `today`, `g48-5k`, `passage-pilot` and `pilot-band`. Their numbers stay in `runs.csv` and [RUNS.md](RUNS.md).

## 25 December 2026

**In the app from now on, for the tab only.** `found1` at a share of 0.5. On 98 train songs, scored by networks that never heard the
artist, 2.2 points more notes are on the right string and fret, on 29 validation songs 0.7. The trade: right strings on the ten
validation songs in standard tuning fell 0.3, against 3.0 more on 32 train songs. The chord shapes still come from the old strings: with
the new ones they got worse (exact shape on validation 28.2 to 24.6, and 24.8 with a shape model trained on the new strings).

**Leave out the song's own tone.** A small classifier trained on the sure notes of a recording judges its other notes
(`experiments/string_sound/own_tone.py`): 86.76 to 87.03 on whole songs, 0.2 on the app's own notes. Too little for one more part.

**Read whole songs, learned from other people's tabs with borrowed sounds.** Most of what is wrong is wrong for a whole passage, so
something must weigh a passage as one. Our songs are too few for that and SynthTab has no sound, so its notes borrow what the listeners
heard of real ones: from one song for a whole passage, so that mistakes come together. A lender is never of the fold that is tested.
The loans are blurred, as the network otherwise learns every single one by heart. It takes the place of the small weigher once it is
better alone; until then the two are averaged.

**No more practice songs for the listeners.** They hear clips better with them and whole songs no better. As lenders to the reader they do help.

**Judge the app on the train songs too.** Validation has ten songs in standard tuning, too few to see two points. `benchmark.run --set train`
gives 98, scored by the five networks that `found.py NAME --save` writes, each without a fifth of the artists.

**The reader doesn't decide whose a note is.** The engine's own chooser is better at it.

**Do not enable the first ensemble.** The app's own notes and tuning gave worse string and voicing
averages on validation. Test the same listeners on the engine's transcriptions of the train songs.
Keep every neighbour when describing a passage. Give no weight in training to a note without a
matching pitch and onset in the main guitar, or whose true string cannot play it in the detected tuning.
Use the same artist split for the engine, listeners and weigher.

**Use the full-precision graph for the next comparisons.** The short timing was 9.8 times faster in
isolation and five folds kept the clip score. This is not a forecast of the time on a busy card.
Keep 48 channels, 256 hidden units and 5,000 steps for the controlled data comparison.

**Keep the passage as an experiment.** It helped single clips but the gain as a separate vote also
appears with a simpler listener. Test the latter against the same validation recordings. The extra
evidence is the difference of the two log probabilities after ruling out unplayable strings.
Use `compare.py` to report gains and losses after hand placement, with uncertainty by artist.

**Time the training loop in isolation.** Compare per-step sampling with a pre-drawn list. Use the same
list for CUDA graphs, channels-last convolutions and fused AdamW, with and without bfloat16.
Leave AdamW outside capture so the learning rate and momentum still change each step. The ordinary
training path stays available. A faster fold still needs the full five-fold comparison.

**Use the separated guitar in the engine.** Only enable it with an explicit model file until validation.
The experiment uses the six-source guitar stem and the sounding pitches, with capo and tuning included.
Average the five listeners of each kind. Fit the final two weighers on predictions from held-out train
artists, then use their average on validation. Keep the existing placing and the default engine unchanged.

**Compare sound inside a passage.** The previous layer only received six guesses per note from each
network. Try 32 successive clips of one guitar, with the frozen sound features of `first`, attack, decay,
overtone shape and the change in tone relative to the passage. Train a bidirectional recurrent network
with a second loss on each note alone. Keep the notes of a chord in pitch order and give a held-out
artist zero weight for the entire window, even as backing. Test on whole songs before keeping it.

**Leave out the backing artist too.** Even after separation, a trace of a backing track can remain.
Pack the artist's fold with each practice clip and exclude it from the corresponding training set.
Older mixes need the generator logs to identify their backing. Leave out any without a known train source.
The earlier pilot predates this check and is exploratory only. Even sampling uses the clip metadata so it works
when the pictures are on the graphics card.

**A module of its own.** The scripts in `experiments/string_sound` grew in two days; what lasts is rewritten here with tests, checked to give
the same clips, weights and answers to the last digit. Experiments still start in the lab.

**Practice songs with certain strings (`band.py`).** Tabs name the string but may be wrong or another version, and there are few notes
high on the neck. Recordings with certain strings are clean, and a network that heard only those does worse on songs than
guessing from the pitch. So known strings go through what our songs go through: an amplifier, a room, a real band, the separator.
If this doesn't help either, the difference lies elsewhere (players, techniques), and more real songs are the way.

**Unclear notes stay in the practice songs.** Of the real songs only clear notes teach, because an unclear one may not be where the tab says.
In a practice song it certainly is, and in a whole song the network has to judge the unclear ones too. (From the second batch on.)

**All of Guitar-TECHS in the practice songs.** Every string has its own track, also in the chords (8,400 notes), the scales (7,000) and the
twelve pieces of music (1,900), and 34 to 57% of the notes are at fret 10 or higher, where our songs have fewest. Checked against the sound: 98 to 100%
of the notes of chords, scales and single notes start where the file says, 90% in the music, but only 56 to 77% in the bends, so those get a small share.
Half is taken straight from the guitar, through our made-up amplifiers, and half as the players' real amplifier sounded. Left out:
harmonics and pinched harmonics, which don't sound as their fret. Practice songs from 2000 on are made this way.

**Draw each pitch evenly from every string (`--evenly`).** Otherwise the network learns that a middle C is mostly on the B string, which
the engine knows already, and stops listening. It costs 2 points overall and gives 8 at the high frets; weighed with the
engine it is a gain. More clips of the rare places should make it one by itself.

**One network for any number of notes.** Separate ones for one, two and three notes at once were worse: each hears less.

**Five networks, each without a fifth of the artists**, the same fifths as the engine's other models, so that every train song can be
scored without cheating and the answers can be weighed with theirs. An artist's songs share guitars, players and habits.

**The first training is without songs** (`--first`), so all five can start from it.

**Guitar-TECHS, not EGDB or GOAT.** Guitar-TECHS is CC BY 4.0 and has every fret of two electric guitars. EGDB has no licence; GOAT is on request only.

**The tabs' strings are good enough.** Where four networks are all sure, they agree with the tab for 98.2% of the notes. Cleaning labels is
not where the points are.

## Looked at and left

- A network that reads a passage: see RUNS.md. The engine's own already knows what tabs teach.
- Learning a song's own strings from the notes already placed: 0.3 points.
- Asking the player: never. The app has to find it out by itself.
