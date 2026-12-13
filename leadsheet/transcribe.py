"""Polyphonic note transcription with Spotify's Basic Pitch (small, CPU-friendly)."""
from pathlib import Path


def transcribe(wav: Path, midi_out: Path) -> list:
    from basic_pitch.inference import predict

    _, midi, events = predict(
        str(wav),
        onset_threshold=0.5,
        frame_threshold=0.3,
        minimum_note_length=60,   # ms
        minimum_frequency=70.0,   # just under low E (82 Hz) for slack tuning
        maximum_frequency=1100.0, # ~19th fret, high E
    )
    midi.write(str(midi_out))
    return [
        {"start": float(s), "end": float(e), "pitch": int(p), "amp": float(a)}
        for s, e, p, a, *_ in events
    ]
