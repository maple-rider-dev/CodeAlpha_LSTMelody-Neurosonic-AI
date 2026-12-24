"""MIDI helpers built on symusic: note extraction for metrics/piano roll, and post-processing.

Post-processing (transpose, tempo scaling, truncation) edits a *decoded* MIDI file. It is not model
conditioning: the model is not told about key or tempo. Conditioning arrives in milestone M7.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _score(path_or_bytes):
    import symusic

    if isinstance(path_or_bytes, (bytes, bytearray)):
        return symusic.Score.from_midi(bytes(path_or_bytes))
    return symusic.Score(str(path_or_bytes))


def notes_from_score(score) -> np.ndarray:
    """(N, 4) float array [onset_s, duration_s, pitch, velocity] over all non-drum tracks."""
    s = score.to("second")
    rows = [(n.time, n.duration, n.pitch, n.velocity)
            for t in s.tracks if not t.is_drum for n in t.notes]
    a = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    return a[np.lexsort((a[:, 2], a[:, 0]))] if len(a) else a


def load_notes(path) -> np.ndarray:
    return notes_from_score(_score(path))


def piano_roll_payload(path, max_notes: int = 20000) -> dict:
    """JSON-friendly note list for the frontend piano roll."""
    score = _score(path)
    s = score.to("second")
    notes = []
    for ti, t in enumerate(s.tracks):
        for n in t.notes:
            notes.append([round(n.time, 4), round(n.duration, 4), int(n.pitch), int(n.velocity), ti])
    notes.sort()
    truncated = len(notes) > max_notes
    tempos = [{"time_s": round(float(t.time), 3), "qpm": round(float(t.qpm), 3)} for t in s.tempos]
    return {
        "duration_s": round(float(s.end()), 3),
        "tracks": [{"index": i, "name": t.name, "program": int(t.program), "is_drum": bool(t.is_drum),
                    "notes": len(t.notes)} for i, t in enumerate(s.tracks)],
        "tempos": tempos[:200],
        "notes": notes[:max_notes],
        "truncated": truncated,
    }


def postprocess_midi(src, dst, transpose: int = 0, tempo_scale: float = 1.0,
                     max_seconds: float | None = None) -> None:
    """Transpose (semitones, clamped to 0-127), scale tempo (2.0 = twice as fast), truncate."""
    import symusic

    if not 0.25 <= tempo_scale <= 4.0:
        raise ValueError("tempo_scale must be in [0.25, 4]")
    if not -24 <= transpose <= 24:
        raise ValueError("transpose must be in [-24, 24] semitones")
    score = _score(src)
    if transpose:
        for t in score.tracks:
            if t.is_drum:
                continue
            for n in t.notes:
                n.pitch = int(min(127, max(0, n.pitch + transpose)))
    if tempo_scale != 1.0:
        if len(score.tempos) == 0:
            score.tempos.append(symusic.Tempo(0, 120.0))
        for t in score.tempos:
            t.qpm = float(t.qpm) * tempo_scale
    if max_seconds is not None:
        limit = float(max_seconds)
        s = score.to("second")
        # clip_end=False keeps notes that *start* before the limit (clip_end=True would drop any
        # note crossing it); then shorten those notes so nothing sounds past the limit.
        s = s.clip(0, limit, clip_end=False)
        for t in s.tracks:
            for n in t.notes:
                if n.time + n.duration > limit:
                    n.duration = max(1e-3, limit - n.time)
        score = s.to("tick")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(dst))
