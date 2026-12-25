"""A second listener for the guitar: MuScriptor (Rouard et al., 2026), if it is installed.

It writes down every instrument of a recording; all but the drums is kept here. The code is MIT, the
weights are CC BY-NC 4.0 with terms of their own that each user has to accept on Hugging Face
(https://huggingface.co/MuScriptor/muscriptor-medium), so Leadsheet never downloads them: it uses them
when the `muscriptor` package is installed and LEADSHEET_MUSCRIPTOR is the model's folder.
"""
import os
from importlib.util import find_spec
from pathlib import Path

LAG = 0.02  # seconds it writes notes late


def weights_path():
    folder = os.environ.get("LEADSHEET_MUSCRIPTOR")
    return Path(folder) / "model.safetensors" if folder else None


def available():
    path = weights_path()
    return bool(path and path.exists() and find_spec("muscriptor"))


def predict(wav, device=None):
    """The notes of a recording: arrays "start", "end", "pitch", "guitar" and "distorted"."""
    from muscriptor import NoteEndEvent, NoteStartEvent, TranscriptionModel
    model = TranscriptionModel.load_model(weights_path(), device=device)
    began, notes = {}, []
    for event in model.transcribe(str(wav), batch_size=8, prelude_forcing=False):
        if isinstance(event, NoteStartEvent):
            began[event.index] = event
        elif isinstance(event, NoteEndEvent) and event.start_event_index in began:
            note = began.pop(event.start_event_index)
            notes.append((note.start_time, event.end_time, note.pitch, note.instrument))
    return as_arrays(notes)


def as_arrays(rows):
    """Arrays for (start, end, pitch, instrument) rows."""
    import numpy as np
    rows = [r for r in rows if r[3] != "drums"]
    return {"start": np.array([r[0] for r in rows], np.float32), "end": np.array([r[1] for r in rows], np.float32),
            "pitch": np.array([r[2] for r in rows], np.int16),
            "guitar": np.array(["guitar" in r[3] for r in rows], bool),
            "distorted": np.array([r[3].startswith("distorted") for r in rows], bool)}


def notes(heard):
    """`predict`'s arrays as notes, on time."""
    rows = zip(*(heard[k].tolist() for k in ("start", "end", "pitch", "guitar", "distorted")))
    return [{"start": max(a - LAG, 0.0), "end": b, "pitch": p, "amp": 0.6, "conf": 0.7, "guitar": g, "distorted": d}
            for a, b, p, g, d in rows]
