"""Rules about the video and its audio."""
import re

import numpy as np

from .. import recordings

OTHER = recordings.OTHER.replace("karaoke", "karaoke|instrumental|nightcore|8d|reverb|bass boosted|speed up|tribute")
SILENT = 0.003  # of full scale


def other_version(video, song):
    """The words in the video's title that say it isn't the song's usual recording, such as "live"."""
    own = recordings._plain(song.title)
    return sorted(set(re.findall(OTHER, recordings._plain(video["title"]))) - set(re.findall(OTHER, own)))


def levels(path, sr=22050, size=2205):
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    y = y[:len(y) // size * size].reshape(-1, size)
    return np.sqrt((y ** 2).mean(axis=1))


def sounding(levels):
    """(first, last) second that isn't silent, from the loudness ten times a second."""
    loud = np.flatnonzero(levels > SILENT)
    return (loud[0] / 10, (loud[-1] + 1) / 10) if len(loud) else (0.0, 0.0)


def guitar_level(whole, guitar, playing):
    """How loud the separated guitar is against the whole recording while the tab's guitar plays, in decibels."""
    n = min(len(whole), len(guitar), len(playing))
    on = playing[:n]
    if not on.any():
        return -99.0
    power = lambda x: float((x[:n][on] ** 2).mean()) + 1e-12
    return 10 * np.log10(power(guitar) / power(whole))
