"""The benchmark: which songs it has, what they are like, and how each engine version scored.

    python -m benchmark             # check songs.csv and scores.csv, print the balance
    python -m benchmark overview    # rewrite OVERVIEW.md and each split's data_statistics.md from them
    python -m benchmark missing     # songs whose .gp or .json isn't in data/ yet
    python -m benchmark import DIR  # take in the .gp and .json files of a folder
    python -m benchmark audio       # find, check and keep the recording of each of them

README.md here explains the files and the rules.
"""
from .catalog import GENRES, METER_CLASSES, Song, load, problems

__all__ = ["GENRES", "METER_CLASSES", "Song", "load", "problems"]
