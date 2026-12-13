"""Tempo, beats, downbeats, key and coarse chords with madmom (CPU, light)."""
import numpy as np
from madmom.features.chords import CNNChordFeatureProcessor, CRFChordRecognitionProcessor
from madmom.features.downbeats import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor
from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label


def analyze_rhythm(wav: str, beats_per_bar=(2, 3, 4)) -> dict:
    act = RNNDownBeatProcessor()(wav)
    tracked = DBNDownBeatTrackingProcessor(beats_per_bar=list(beats_per_bar), fps=100)(act)
    beats = tracked[:, 0]
    pos = tracked[:, 1].astype(int)
    ibi = float(np.median(np.diff(beats)))
    return {
        "beats": beats.tolist(),
        "beat_pos": pos.tolist(),
        "beats_per_bar": int(pos.max()),
        "bpm": round(60.0 / ibi, 1),
    }


def analyze_key(wav: str) -> str:
    return key_prediction_to_label(CNNKeyRecognitionProcessor()(wav))


def coarse_chords(wav: str) -> list:
    """Major/minor chord segments (start, end, label) — used as a root prior."""
    segs = CRFChordRecognitionProcessor()(CNNChordFeatureProcessor()(wav))
    return [(float(s), float(e), str(c)) for s, e, c in segs]
