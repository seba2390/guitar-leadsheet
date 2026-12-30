<p align="center">
  <img src="app/assets/icon.png" width="112" alt="Leadsheet logo">
</p>

<h1 align="center">Leadsheet</h1>

<p align="center">
  Turn a song recording into a guitar lead sheet.
</p>

<p align="center">
  <a href="https://github.com/seba2390/guitar-leadsheet/releases/latest"><img src="https://img.shields.io/github/v/release/seba2390/guitar-leadsheet?style=flat-square&color=55705C&label=release" alt="Latest release"></a>
  <a href="https://github.com/seba2390/homebrew-tap"><img src="https://img.shields.io/badge/brew-seba2390%2Ftap-55705C?style=flat-square&logo=homebrew&logoColor=white" alt="Homebrew"></a>
  <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux-6E706B?style=flat-square" alt="Platforms: macOS and Linux">
  <img src="https://img.shields.io/badge/built%20with-Rust%20%2B%20Python-6E706B?style=flat-square" alt="Built with Rust and Python">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/seba2390/guitar-leadsheet?style=flat-square&color=6E706B" alt="License: MIT"></a>
</p>

Drop in an audio or video file, or paste a YouTube or Instagram link. Leadsheet works out the key, tempo, time signature, chords, strumming pattern and guitar notes, and makes a PDF with chord names, notes and tab. Everything runs on your computer.

You can also play the result in the app: the recording, or a guitar playing the tab or the chords, at any speed, with a metronome, and with the bars you want to practise on repeat.

## Install

- **macOS:**

  ```bash
  brew install --cask seba2390/tap/leadsheet
  ```

- **Linux (x86_64 and ARM64):** paste the command for your system into a terminal. It picks the
  right download for your processor.
  - Debian, Ubuntu 24.04 or newer:

    ```bash
    curl -fLO https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.8/leadsheet_0.1.8-1_$(dpkg --print-architecture).deb && sudo apt install ./leadsheet_0.1.8-1_$(dpkg --print-architecture).deb
    ```

  - Fedora and other RPM-based systems:

    ```bash
    sudo dnf install https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.8/leadsheet-0.1.8-1.$(uname -m).rpm
    ```

  - Any other distribution (installs for your user only, no root, and adds "Leadsheet" to your
    app launcher; you need Python 3.10–3.12 with venv and headers, ffmpeg, LilyPond 2.24+, git
    and a C compiler):

    ```bash
    curl -fL https://github.com/seba2390/guitar-leadsheet/releases/download/v0.1.8/leadsheet-v0.1.8-linux-$(uname -m).tar.gz | tar xz && leadsheet-v0.1.8-linux-$(uname -m)/install.sh
    ```

  Or download the files yourself from [Releases](https://github.com/seba2390/guitar-leadsheet/releases).

The first time you open it, Leadsheet downloads its models (about 1.7 GB on disk, or 3.4 GB with an NVIDIA card or an Apple chip and 16 GB of memory).

## How good is it?

**0.1.9 on 43 held-out songs:** Leadsheet got the sounding tuning right on 25 songs (58.1%) and the capo on 36 (83.7%). On 35 songs with enough matched notes, it put 54.1% of those notes on the right string and fret. Check the tuning before relying on the tab.

![Scores on the same 43 train and validation songs](benchmark/progress.svg)

The chart compares versions on **43 different songs** used for development. We turned off 0.1.3's tempo chooser because it may have learned from the same artists. The 0.1.7 models learned from some material that later failed our checks.

<details>
<summary>What each score means</summary>

Leadsheet's result is compared with a full guitar tab of the same recording.

- **Time signature:** songs with the right one. 6/8, 9/8 and 12/8 count as the same, and songs that change time signature are left out.
- **Tempo:** songs where it is within 4%. Half or double the tempo counts as wrong.
- **Chords:** share of the time that the root and major or minor are right.
- **Key:** songs with the right key, major or minor included.
- **Sounding tuning:** songs where all six open strings sound the right note, with any capo on.
- **Capo:** songs where the capo fret is right, including no capo.
- **Guitar notes:** one score for two things: how many of the notes shown are really played, and how many of the main guitar's notes are found.
- **String and fret:** of the main guitar's notes that were found, how many are in the right place on the neck.
- **Exact chord shape:** share of the time that every string of the chord is right. One wrong string and it counts as wrong. The last row counts only standard tuning without a capo.

</details>

Use the result as a starting point and check it by ear. The exact place on the neck is still the weak spot. Leadsheet works out the tuning and capo automatically; you can also set them yourself.

[All scores](benchmark/OVERVIEW.md#scores-by-version) · [How they are measured](benchmark/README.md)

## More

- [What's new](CHANGELOG.md)
- [How it works, and building it from source](DEVELOPING.md)
- Only use links to recordings you're allowed to download.

## License

Leadsheet's code is [MIT](LICENSE). Some of the models it uses are for non-commercial use only: [the licenses of the parts](DEVELOPING.md#licenses-of-the-parts).
