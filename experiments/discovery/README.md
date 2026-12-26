# Can a second listener recover the missing guitar notes?

This follows the [attribution experiments](../attribution/README.md).
**Keep the hand tracker at `12d50b5`.** The second listener finds
missing attacks, but even selective recovery lost more precision than
it gained in recall. All comparisons here are
on admitted **train** recordings, with five folds by artist. Of 41 songs,
36 by 33 artists have a tight enough alignment to score notes. No new
validation or test scores. See the [scoring definitions](../attribution/README.md#control):
Notes precision can credit another player; main precision cannot. Exact
TAB also requires the correct string and fret. Average percentages over
songs, including F, unless explicitly counting events.

## Is enrollment the problem?

Change the reference examples of the guitar sound, not the queries or
the trained reader. Compare automatic examples with the same number of
strong main-guitar matches from the tab. The latter is a diagnostic only:
the other players can still be audible. Use remote examples, excluding
near-copies, as in the [original fingerprint](../attribution/identity.py).

On same-pitch main/other pairs of similar amplitude, reference selection
raised the mean ranking score from 68.45 to 75.41 (5,434 pairs across
25 songs). The median song gained only 0.72 points, 15 improved, and
random examples scored 61.65. Better ranking did not beat the app:

| After placement | Notes F | Main P | TAB recall | TAB F | String and fret |
|---|---:|---:|---:|---:|---:|
| Default | 69.81 | 53.45 | 58.89 | 48.06 | 79.28 |
| Automatic bank | 69.53 | 53.77 | 57.03 | 47.69 | 78.30 |
| Reference bank at inference | 69.73 | 53.92 | 57.70 | 47.85 | 78.87 |

With a second seed, **before** placement, automatic to reference went
70.10 to 70.32 Notes F. Giving the fit reference banks too reached
70.52 (default 70.28). Not usable without the answer. Drop this route
for this fingerprint, not a general conclusion about isolated examples.

Partitioning each song's candidates into eight groups by timbre, stereo
balance and playing behavior gave 31.01 F against main matches for the
chosen group. Even choosing the best group by reference gave only 35.87.
Starting with strong passages instead, add remote neighbors three times,
excluding the query's 24-second block and a six-second margin. Main matches
among additions fell from 67.35% to 51.37%. Requiring a plausible family
and both isolated readers kept 68.54% at round three, but ranking barely
moved (69.47 to 69.76). Do not self-train on these additions.

## Waveform experiments

Use the existing cache of [GuitarSet](https://zenodo.org/records/3371780)
(CC BY 4.0, Xi et al.). Take 12 seconds from each of 360 performances
and render the same rhythms again with the repository's synthetic
strings, cutting off the previous sound on the same string. This gives
720 clips and 50,903 labels across the two versions, not independent
performances. Mix two-second crops with random stereo position and
sometimes a competing guitar. For the band condition, use drums, bass,
voice and piano separated from admitted train windows outside the
evaluated fold. Downweight uncertain backgrounds; mask guitar collisions.
These are estimated stems, not known clean negatives.

Inspired by [Onsets and Frames](https://github.com/magenta/magenta/tree/main/magenta/models/onsets_frames_transcription),
predict attacks and sustains together from stereo harmonic magnitudes,
sidebands and balance at 50 frames/s. No chooser or pitch-network maps.
Use the same 850 updates and fixed 0.5 attack threshold. The last column
is the **net** change in main recall when adding proposals to the unfiltered
pool (86.05%). It is not the change in final TAB.

| Practice, evaluated on isolated guitar | Notes P | R | F | Main F | Added recall |
|---|---:|---:|---:|---:|---:|
| Rendered only (`exact`) | 52.68 | 48.04 | 48.97 | 44.69 | 2.09 |
| Rendered + microphone (`acoustic`) | 46.30 | 59.05 | 50.16 | 44.94 | 2.89 |
| Both + band (`studio`) | 40.39 | 64.64 | 48.04 | 42.33 | 3.75 |

On the mix instead, Notes F was 40.89, 44.10 and 45.34 respectively.
Test whether conditioning a stereo mask on six remote, automatically
chosen clips can beat the isolated stem. The mask with the `studio`
listener got 31.62 Notes F, against 24.54 with the residual as query and
26.21 with a zero query. Conditioning helps this mask but it is worse
than both the mix and the existing separator. Drop it.

Finally give the reader 850 updates on real, aligned, nonheld train
windows with both views, weak supervision for unmatched events and
pitch shifts. Average the two views' logits. From scratch, rendered and
band initializations respectively: 48.60, 49.22, 49.04 Notes F and
42.52, 43.08, 42.90 main F. Only 5.27%, 5.28%, 5.54% of predictions
more than 100 ms from every same-pitch raw proposal matched the main
part in the union, on average. Small differences do not justify transfer.

## Combining listeners

Use a single external-only `acoustic` network for all rows, never a
stack of predictions whose upstream fit saw the outer artist. Score
existing proposals and additional peaks from the isolated stem more
than 100 ms from any same-pitch proposal on the recording clock. Train
shallow boosted trees on the other four folds' fixed pitch maps, with
or without waveform attack, octave, partial and sustain evidence.
Predict match outcomes, not verified instrument identity. Give half
credit to other-only matches. Average with the existing fold chooser
only at inference. The equal-count variant reassigns the original
confidence values by rank within a song. Recovery leaves existing
proposals alone and uses the learned score for extra peaks only.

Before placement, adding all 16,155 isolated peaks to the raw pool
gave 928 net additional main matches (+1.42 recall points per song).
Adding them to the **kept** notes dropped Notes F from 70.28 to 64.00.
The learned recovery filter admitted 373 peaks, worth 120 net extra
raw matches (+0.13 points); kept Notes F was 70.27. The raw-pool
counts use one-to-one rematching, not a claim that every unmatched
peak is silent. This uses one frozen reader and a distance exclusion,
not the unrestricted pool union with a different seed per fold above.

| After diagrams and hand tracking | Notes P | R | F | Main P | TAB P | R | F | String and fret | Shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 69.52 | 72.21 | 69.81 | 53.45 | 43.90 | 58.89 | 48.06 | 79.28 | 23.91 |
| Fixed maps, original proposals | 69.59 | 71.05 | 69.39 | 53.21 | 43.70 | 57.32 | 47.60 | 78.50 | 23.62 |
| Waveform witness, original proposals | 69.74 | 71.11 | 69.49 | 53.26 | 43.66 | 57.22 | 47.54 | 78.18 | 23.44 |
| Witness, original kept count | 69.23 | 71.87 | 69.57 | 53.15 | 43.65 | 58.19 | 47.79 | 78.81 | 23.02 |
| Recovery only | 69.36 | 72.34 | 69.80 | 53.36 | 43.81 | 58.99 | 48.05 | 79.25 | 23.87 |
| Witness + recovery | 69.59 | 71.26 | 69.49 | 53.17 | 43.56 | 57.31 | 47.52 | 78.11 | 23.45 |

Recovery was closest. Exact TAB F changed by +0.02, -0.01, -0.10,
-0.02 and +0.05 across folds. Only 7 of 33 artists improved. Mean
artist change -0.016, paired artist bootstrap 95% interval -0.062 to
+0.033 points; -0.039 without the two largest gains. Standard string
went from 79.29 to 79.27 and standard exact voicing from 31.68 to
31.52. No candidate earned validation or downstream refitting.

The deterministic replay reproduced all control scores exactly and
took 288 s for six variants on all 41 songs with six workers. Repeating
the external-only fit reproduced the frozen reader's weights exactly.
The first fusion files omitted the verifier's time and pitch columns;
the repeat saved them, matched every original prediction and extra
proposal exactly across all 41 songs, and passed the input checks.

## Check the annotations without changing them

All 62,327 main labels were consistent with their open strings and frets.
There were no simultaneous duplicate or contradictory same-string labels.
Looking across all main attacks for distant waveform copies with cosine
similarity at least 0.98 over both 1.6 s and the central 200 ms gave
50 hits in two songs. Ten counterparts lacked the pitch within 150 ms,
all in one song. Only three coincided with unmatched engine outputs.
This is evidence for specific inconsistencies, not a dataset-wide rate.

Of 25,004 outputs unmatched to any part, 6,210 passed the exclusions
for nearby attacks, releases, harmonics, boundaries and control availability.
Two rising partials supported 1,108 of them (17.84% pooled; 21.63% mean
per song), versus song means of 3.52% on nearby absent pitches and
4.39% at shifted times. The same test supported only 38.54% of tested
main matches and 44.67% of other-only matches. It cannot assign a player
or justify rewriting a label. No label, eligibility or scoring changes.

## Reproduction

Use the [previous setup and fixed sources](../attribution/README.md#reproduction)
through `audio`, `mixtures` and `screen --capture --all`, including the
guard and environment. Use a fresh private workspace with the checked
GuitarSet cache and only the 41 train inputs. Verify the fold assets,
roster, clock, input and model hashes before reuse. Rebuild after any
input, option, source, model or split change. The recovered workspace
had 1,110 input checksums and 720 GuitarSet checksums. One separation
job. No new downloads, application weights or ledger entries.

```sh
study() { guard experiments.discovery."$@"; }
study enroll
probe verify automatic reference
probe replay anchors automatic reference --all --jobs 6 --deterministic
study sensitivity
probe verify blind1 given1 ideal1
probe screen blind1 given1 ideal1 --all
study groups
study audit
study practice
study direct exact --tags made --all
study direct acoustic --all
study direct studio --band --all
study extract masks --all
study transfer adapt
study fusion
probe verify fusion
probe replay fusion_full fusion+control fusion+witness fusion+density fusion+recovery fusion+combined --all --jobs 6 --deterministic
probe report fusion_full
```
