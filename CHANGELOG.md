# Changelog

What changed in each Leadsheet release. The app shows the newest section when it offers an
update. `app/script/release.sh` dates the Unreleased section when it releases it.

## [Unreleased]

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

[Unreleased]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/seba2390/guitar-leadsheet/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/seba2390/guitar-leadsheet/releases/tag/v0.1.0
