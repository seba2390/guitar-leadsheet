"""The five parts of the train songs' artists: a train song is only scored with models that never saw its artist."""
import hashlib

FOLDS = 5


def fold(artist):
    return int(hashlib.md5(artist.encode()).hexdigest(), 16) % FOLDS
