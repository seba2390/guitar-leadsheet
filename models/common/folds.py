"""The five parts of the train songs' artists: a train song is only scored with models that never saw its artist."""
import hashlib

FOLDS = 5


def fold(artist):
    return int(hashlib.md5(artist.encode()).hexdigest(), 16) % FOLDS


def held_artist(songs, k):
    """Select the same upstream models throughout an outer fold. For the app, use each song's own fold."""
    if k is None:
        return None
    return next(s.artist for s in songs if fold(s.artist) == k)
