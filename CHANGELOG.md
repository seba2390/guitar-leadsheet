# Changelog

What changed in each Leadsheet release. The app shows the newest section when it offers an
update. `app/script/release.sh` dates the Unreleased section when it releases it.

## [Unreleased]

## [0.1.9] - 2026-12-30

- **Release test**: on 43 held-out songs, the note F-score rose from 69.0% to 70.0% and the right string and fret from 53.3% to 54.1% (35 eligible songs). Sounding tuning (25 songs, 58.1%), capo (36, 83.7%), key, tempo and time signature are the same as in 0.1.8, and no score fell by more than 0.1. These songs were scored twice: a first candidate that followed the fretting hand failed the test and was not released.
- **Notes**: Leadsheet now takes the voice, drums and bass out with Meta's new Stem Fission before it chooses the guitar's notes. On the 43 train and validation songs of the chart, the note score rose from 69.3% to 70.5%; the right string and fret, tuning and chords stayed the same. In standard tuning without a capo, exact chord shapes fell from 29.6% to 28.7% (eight songs) and the right string from 62.2% to 61.5% (15 songs). It needs an NVIDIA card, or an Apple chip with at least 16 GB of memory; without one, Leadsheet chooses the notes as before. [What was tried](experiments/fission/README.md).
- **Setup**: after this update Leadsheet sets up its engine again, once. Where Stem Fission runs, that downloads 1.8 GB more than before.
- **Mac**: PyTorch can get a step of the networks wrong on Apple graphics without saying so; we saw it on a virtual Mac, not on an M1 Pro. The engine now does that step another way, so what it hears no longer depends on it. A Mac with under 16 GB also listens for notes in smaller pieces, and goes on with the processor if its graphics memory still runs out: on a virtual Mac with 7 GB, 0.1.8 sometimes failed there.
- **Research**: A [second guitar listener](experiments/discovery/README.md) found missed notes, but its extra guesses cost more precision than it gained in recall. No change to the app.
- **Research**: Added a [train-only comparison of guitar fingerprints, mixtures and hand placement](experiments/attribution/README.md). The app keeps its current transcription models.
- **Research**: following the fretting hand through a song gained 9 points in string and fret on the development songs, but [a release test](experiments/fission/README.md#the-release-tests-of-2026-12-30) with it fell by 6. It is left out: notes are placed as in 0.1.8.
- **Benchmark**: Guitar Pro tabs with a marked pickup no longer start the first full bar late.

## [0.1.8] - 2026-12-26

- **Release test**: on 43 held-out songs, Leadsheet got the sounding tuning right on 25 (58.1%) and capo on 36 (83.7%). On 35 eligible songs, the note F-score was 69.0% and 53.3% of matched notes were on the right string and fret. Tuning was less reliable here than on the development songs below.
- **Automatic tuning and capo**: Leadsheet listens for pitches that keep ringing throughout the song. On the same 43 train and validation songs as the 0.1.7 rerun, sounding tuning rose from 60.5% to 90.7%, capo from 79.1% to 95.3% and the right string and fret from 51.8% to 68.2%.
- **Chord diagrams**: for alternate tunings, Leadsheet now searches for playable shapes that match the pitches it hears. Exact shapes across all tunings rose from 12.1% to 19.9%. Standard tuning without a capo fell from 32.3% to 29.6% on eight eligible songs. Chord root, major/minor, sevenths and note precision also fell slightly. See the [comparison and limitations](experiments/neck/README.md#the-018-candidate).
- **Models**: the new fit uses 41 train songs and 102 guitars from admitted passages, excluding validation and test artists. The [benchmark chart](benchmark/OVERVIEW.md) now compares the same recordings, separately from the old benchmark.
- **Tuning**: a nearly silent overtone in the guitar track could make the finder more confident that a bass note belonged to the guitar. The finder now limits the effect of extreme volume ratios.
- **Benchmark**: locally supplied recordings can now be confirmed against the tab without downloading them again. The [49-song baseline](experiments/expanded/README.md) includes six recordings previously skipped.
- **Training**: check the passage guide again when reading a tab, keep fingering examples and string clips inside admitted passages, and use each fold's own available transcriptions.
- **Benchmark**: repeated runs can reuse overtone measurements. A [clean retraining baseline](experiments/clean/README.md) keeps held-out artists out of both note passes and the models trained on their predictions.
- **Benchmark**: a song with several guitars can now teach by the passages in which one of them plays alone, checked by [rules of their own](benchmark/admission/README.md). It is never scored.
- **Benchmark**: [everything was trained again](experiments/expanded/README.md) with those passages added. They gave no clear gain by themselves.
- **Benchmark**: three rules for passages are gone. A song may now teach by passages when its artist has a validation or test song, whatever split it was drawn for before it failed the checklist, and however few notes its guitar has in all. Another version of a benchmark song still may not. A validation or test song whose artist taught by passages is scored with models that never heard that artist.
- **Benchmark**: 11 more songs passed the checklist, 92 in all (41 train, 8 validation, 43 test), and [99 songs with several guitars](experiments/passages/README.md) may now teach by passages: 111 guitars, 99 minutes. This fit leaves out nine passage guitars by validation or test artists.
- **Tempo**: the chooser for a guitar recorded alone was learned again, from GuitarSet and the train songs that passed the checklist. Its [training](models/tempo/README.md) is now in the repository.
- **Training**: the chord namer trains equally long however few songs there are. On the clean songs that gives 77% of the major and minor chords instead of 59%.
- A song with a string tuned very low no longer stops the engine while it looks for chord shapes.
- **Tablature**: Leadsheet now listens for which string each note is played on: a thick string rings differently from a thin one.
- **Tablature**: a chord that comes back in a song is now played in the same place every time, and chords that follow each other stay on the same strings when they can, as guitarists do.
- **Speed**: listening for the strings takes about a tenth of the time, with the same result. It uses all cores and the graphics card, on Mac and on Linux.

## [0.1.7] - 2026-12-24

- **Speed**: the engine works out a song a good deal faster on a Mac with an Apple chip, and several times faster on a large NVIDIA card, even with the extra listening described under Notes. madmom's networks for beats, chords and key are now compiled or run on the graphics card (CUDA or Apple's Metal), the guitar network hears the whole song in one go, and Demucs no longer goes back and forth between Metal and the processor.
- **Tuning and capo**: on Auto, Leadsheet finds the right tuning in 69% of the 128 test songs (was 65%), and in 65% of the harder train and validation songs (was 51%). With it, 56% of the notes found in the test songs are on the right string and fret (was 51%). A new network knows which notes lie well under the hand in each tuning. It also listens for notes below the lowest string of a guitar in standard tuning, once the bass is taken out: a low D means a string is tuned down. The overtones tell whose a low note is when the bass plays along. It now knows DADGAD, open D, open G and double drop D as well, but still seldom recognizes them: set those yourself.
- **Notes**: 69% of the notes in the tab are now ones someone plays (was 66%), and 68% of the main guitar's notes are found (was 67%). The exact chord shape is right 14% of the time (was 9%). It also listens to the guitar by itself, as Demucs' six-stem model hears it, and looks at every note a second time once it knows what the same place in similar bars says. That takes a Mac with an Apple chip about 45 seconds more for a song of four minutes.
- **Setting only the capo or only the tuning** now leaves the other to Leadsheet. Before, a capo alone meant standard tuning, and a tuning alone meant no capo. If you say where the capo is, or that there is none, the tuning is right about ten points more often.
- **More tunings to choose from** in Settings: Drop C, DADGAD, open D and open G.
- The engine has to be set up once more after this update. Your songs are kept.
- **Tablature**: two-digit frets no longer run into the numbers beside them. All of a song's bars have the same width, with room for its fullest one, a pickup bar too.

## [0.1.6] - 2026-12-24

- **Macs with Apple chips**: a song no longer fails with "could not create a primitive". PyTorch 2.16, which newly set up engines have, broke the network that chooses the strings.
- **Remember my sign-in** (Settings > Links, off unless you turn it on): keeps a copy of your YouTube and Instagram sign-in in a file only your account can open, so macOS doesn't ask for your password again until the sign-in expires. Forget deletes it.
- Without it, your browser's sign-in is now read at most once a song. Before, one link could bring up the password box twice.
- Settings explains the password box that macOS shows for Chrome and Brave.

## [0.1.5] - 2026-12-24

- **YouTube links**: a link no longer fails with "Requested format is not available" when YouTube asks for a sign-in. The engine now comes with what yt-dlp needs to read YouTube's formats (its challenge solver, and Deno to run it).
- The engine has to be set up once more after this update. Your songs are kept.

## [0.1.4] - 2026-12-24

A redesigned song page that shows the whole song at a glance, and plays it.

- **Playing**: hear the recording itself, a guitar playing the tab, or a guitar strumming the chords, and switch between them as they play. The tab, the chart and the chord panel follow along.
- **Practising**: a metronome on the song's own beats, a speed from 40 to 120% that keeps the pitch, and repeat. Two knobs under the song map choose the bars to play.
- **Guitar sounds**: Nylon A, Nylon B or Steel, all recorded notes.
- **Keyboard**: space plays and pauses; the arrow keys go from bar to bar, or move the knob you touched last.
- **Song map**: every bar in the color of its chord. Click or drag on it to go anywhere in the song.
- **Chords**: the main chords on top, the progression below in bars of equal width with each chord in its color, and a panel for the chosen chord: its shape, every bar it is played in (click one to go there), related shapes and the strumming pattern.
- **Tablature**: now the view a song opens in, with up to four bars on a line, and a panel with the shapes of the chords on screen.
- Point at a chord name in either view to see how it is played at that spot.
- Scrolling is smooth in long songs; only what is on screen is drawn.
- Beside a song the sidebar shows only its icons, to leave the song more room; a button brings it back.
- Key, tempo, meter, tuning and length stand together at the top, and chord names have real flat and sharp signs.
- **Time signatures**: 6/8 is told from 3/4, and 5/4 and 7/4 are found without asking for them. On the songs it was tuned on, the time signature is right 93% of the time (was 78%) and the tempo 88% (was 77%).
- **Tablature**: notes go on the string a guitarist would play them on more often: a network learned that from the tabs of thousands of songs, and from the sound of each string. For artists it had not seen, 64% of the notes found are on the right string in standard tuning (was 54%). Notes struck together are always within one hand's reach; what that hand can't reach is taken for another player's and left out.
- **Voicings**: a network that read thousands of tabs finds the whole shape held in each chord, and looks at where else the song has that chord. For artists it had not seen, 59% of a shape's notes are right (was 46%) and 23% of the shapes exactly (was 8%).
- **Tuning and capo**: the tab, the shapes, the sheet and the guitar you hear now follow how the guitar is tuned: a half or whole step down, drop tunings, open tunings and a capo. Before, every song was written for standard tuning, so in more than half of them no fret could be right. Settings > Transcription has both, for when you know them; on Auto, Leadsheet listens for them, which is right for all six strings in 56% of the songs (was 47%), but seldom with a drop tuning or a capo: set those yourself. For artists it had not seen, 49% of the notes found are now on the right string and fret (was 32%), and far more when the tuning is right.
- **Key**: found from how the song's chords, cadences and phrases sit in each key, learned from songs whose key is known. For artists it had not seen it is right 79% of the time (was 74%).
- **Chords**: a verse is read together with the other verses like it, a small network learned from tabs weighs everything heard on each beat, and whether a chord has a seventh is decided once for the whole song. For artists it had not seen, the root is right 84% of the time (was 83%), major or minor 84% (was 81%) and seventh chords 71% (was 64%).
- **Guitar notes**: a second network, Dettato, listens to the whole band, and a small model learned from tabs chooses which of all the notes heard go into the tab. For artists it had not seen, the notes score 63% (was 40%). It is a new download of 61 MB.
- **A second listener**: with MuScriptor installed (optional, see the README), a little more of the guitar's notes is found.
- **Speed**: finding the beats, the chords and their shapes takes a fraction of the time, with the same result, and hardly any when a song is analyzed again with other settings.

The figures are of the same 91 songs with 0.1.3 and this version.

## [0.1.3] - 2026-12-22

A redesigned sheet, and an engine that hears notes, chords and tempo much better.

- **New sheet**: one header with title and artist, tuning, key, feel, tempo, chord shapes and strumming pattern; below it every note on a staff, with the chord names above and the tab underneath. New fonts, fuller pages, and slashes under the chords where the guitar is silent. The chord overview shows the 12 most-played chords at most. Settings > Transcription has a chords-only chart instead.
- **Artist**: shown under the title, from the link or from a file named "Artist - Song".
- **Notes**: a network made for guitar replaces Basic Pitch. Notes right went from 75% to 93% (F, GuitarSet's held-out players), and voicings exactly right from 44% to 53%.
- **Chords in band recordings**: on 68 songs never tuned on, the chord is one the sheet uses 97% of the time (was 94%), and chord changes match better (F 0.60 to 0.72).
- **Off-pitch recordings**: a song tuned between two keys (tape speed, a band tuned to itself) is brought into tune before it is analysed.
- **Tempo and beats**: tempo right on 83% of GuitarSet (was 76%). Slow 6/8 songs are still often read as 3/4, slightly more often than before.
- **Links**: your browser's sign-in is only read when a link needs it, so a YouTube link no longer brings up the keychain password prompt. A download YouTube turns down is tried again.
- **Note names** follow the key: no more A# in F major.
- **Engine**: Leadsheet notices an engine from an older version and offers to set it up again.

## [0.1.2] - 2026-12-17

Crash reports you can send with one click, clearer Settings, and Linux fixed on Ubuntu 24.04.

- **Crash reports**: if Leadsheet quits unexpectedly, it says so the next time it opens and offers to report it. Report on GitHub opens a new issue with what happened filled in, for you to read and send. A song or a setup that fails has the same button. Leadsheet now keeps a log (Show log).
- **Settings**: buttons are easier to see. Download is the one green button; Use is filled, with a clear hover; Remove is red; the model in use is marked.
- **Guitar separation**: a short "Which one?" guide, a Recommended mark, and how fast and how accurate each model is, from the song benchmark.
- **Linux**: the engine installs again on Ubuntu 24.04 and other systems with Python 3.12. Basic Pitch runs on ONNX there, with the same notes.
- **Lead sheet**: the chord diagrams and the strumming pattern are centred on the page, and "Right hand" is now called "Strumming pattern" (also in the app).

## [0.1.1] - 2026-12-17

A much more accurate engine, a tab mode, and a Settings page with the models to download.

- **Tab**: every note on its string and fret, engraved with the bars on the downbeats. Turn it on in Settings > Transcription, or switch a song to its Tab view.
- **Voicings**: FretNet, a network trained for Leadsheet, hears which fret sounds on each string. Voicings exactly right went from 23% to 44% on held-out GuitarSet players.
- **Key and mode**: right on 79% of 68 well-known songs (was 45%), and on 80% of GuitarSet (was 50%).
- **Chords**: chord changes match the Ultimate Guitar sheet far better (F 0.38 → 0.58), and sevenths are named right more often (70% → 78% on GuitarSet).
- **Tempo and bars**: tempo right 76% of the time (was 68%), with a close second tempo shown when there is one; bar lines are found better; 6/8, swing and shuffle feels.
- **Settings**: a sidebar with sections; the guitar-separation models to download, use or remove, each with what it downloads, its size, license and source; every part of the engine with its link and license.
- **Updates**: from this version on, a new release is offered when Leadsheet opens, with what changed, and installed with one click. Settings > About can turn this off.
- **Linux**: .deb, .rpm and a per-user .tar.gz for x86_64 and ARM64.
- **Faster**: a song's voicings take a sixth of the time they did.

The accuracy measurements, and how they were made, are in the README.

## [0.1.0] - 2026-12-16

First release. Turn a recording, a YouTube link or an Instagram link into a guitar lead sheet.

[Unreleased]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.9...HEAD
[0.1.9]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/seba2390/guitar-leadsheet/releases/tag/v0.1.0
