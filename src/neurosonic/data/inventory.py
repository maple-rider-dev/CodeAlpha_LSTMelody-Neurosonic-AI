"""Per-file MIDI validation and metadata extraction.

Parsing uses `symusic` (fast C++ MIDI parser). A file is classified as:

* ``ok``       - parsed, has notes, passes sanity checks
* ``corrupt``  - parse error or not a MIDI file
* ``empty``    - parsed but contains no notes
* ``suspect``  - parsed with notes, but fails a sanity check (reasons recorded)

Two hashes support duplicate detection:

* ``sha256``        - exact byte duplicates
* ``content_hash``  - hash of the time-ordered (onset, pitch, duration) note list, quantized in
  seconds, so files differing only in metadata/track layout/tick resolution collide.
"""

from __future__ import annotations

import hashlib
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_REASONABLE_DURATION_S = 4 * 3600
CONTENT_QUANTUM_S = 0.01  # 10 ms grid for content hashing


@dataclass
class MidiInfo:
    path: str
    status: str = "ok"
    reasons: list[str] = field(default_factory=list)
    error: str | None = None
    sha256: str = ""
    content_hash: str | None = None
    size_bytes: int = 0
    ticks_per_quarter: int | None = None
    duration_s: float | None = None
    n_tracks: int | None = None
    n_notes: int | None = None
    programs: list[int] = field(default_factory=list)
    has_drums: bool | None = None
    n_tempo_changes: int | None = None
    tempo_qpm_first: float | None = None
    tempo_qpm_min: float | None = None
    tempo_qpm_max: float | None = None
    time_signatures: list[str] = field(default_factory=list)
    key_signatures: int | None = None
    n_pedal_events: int | None = None
    pitch_min: int | None = None
    pitch_max: int | None = None
    velocity_mean: float | None = None
    velocity_min: int | None = None
    velocity_max: int | None = None
    note_dur_median_s: float | None = None
    note_dur_max_s: float | None = None
    max_polyphony: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _max_polyphony(intervals: list[tuple[float, float]]) -> int:
    events = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda x: (x[0], x[1]))  # ends before starts at equal time
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


def analyze_midi(path: str | Path, rel: str | None = None) -> MidiInfo:
    import symusic  # imported lazily so metadata-only code works without it

    path = Path(path)
    data = path.read_bytes()
    info = MidiInfo(path=rel or path.as_posix(), size_bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
    if data[:4] != b"MThd":
        info.status, info.error = "corrupt", "missing MThd header"
        return info
    try:
        score_t = symusic.Score.from_midi(data)
        score = score_t.to("second")
    except Exception as e:  # noqa: BLE001 - any parser failure means corrupt
        info.status, info.error = "corrupt", f"{type(e).__name__}: {e}"[:300]
        return info

    info.ticks_per_quarter = int(score_t.ticks_per_quarter)
    info.n_tracks = len(score.tracks)
    info.programs = sorted({int(t.program) for t in score.tracks if not t.is_drum})
    info.has_drums = any(t.is_drum for t in score.tracks)
    info.n_pedal_events = sum(len(t.pedals) for t in score.tracks)
    info.key_signatures = len(score.key_signatures)
    info.time_signatures = sorted({f"{ts.numerator}/{ts.denominator}" for ts in score.time_signatures})
    tempos = [float(t.qpm) for t in score.tempos]
    info.n_tempo_changes = len(tempos)
    if tempos:
        info.tempo_qpm_first, info.tempo_qpm_min, info.tempo_qpm_max = (
            round(tempos[0], 3), round(min(tempos), 3), round(max(tempos), 3))

    notes = [(float(n.time), float(n.duration), int(n.pitch), int(n.velocity))
             for t in score.tracks if not t.is_drum for n in t.notes]
    drum_notes = sum(len(t.notes) for t in score.tracks if t.is_drum)
    info.n_notes = len(notes) + drum_notes
    info.duration_s = round(float(score.end()), 3)
    if info.n_notes == 0:
        info.status = "empty"
        return info

    if notes:
        pitches = [n[2] for n in notes]
        vels = [n[3] for n in notes]
        durs = [n[1] for n in notes]
        info.pitch_min, info.pitch_max = min(pitches), max(pitches)
        info.velocity_min, info.velocity_max = min(vels), max(vels)
        info.velocity_mean = round(statistics.fmean(vels), 2)
        info.note_dur_median_s = round(statistics.median(durs), 4)
        info.note_dur_max_s = round(max(durs), 3)
        info.max_polyphony = _max_polyphony([(n[0], n[0] + n[1]) for n in notes])
        q = CONTENT_QUANTUM_S
        canon = sorted((round(s / q), p, round(d / q)) for s, d, p, _ in notes)
        info.content_hash = hashlib.sha256(repr(canon).encode()).hexdigest()

        if any(d <= 0 for d in durs):
            info.reasons.append("zero_or_negative_duration_notes")
        if any(v == 0 for v in vels):
            info.reasons.append("zero_velocity_notes")
    if info.duration_s > MAX_REASONABLE_DURATION_S:
        info.reasons.append("duration_over_4h")
    if info.reasons:
        info.status = "suspect"
    return info


def find_duplicates(infos: list[MidiInfo]) -> dict[str, list[list[str]]]:
    """Groups of paths sharing an exact byte hash or a note-content hash."""
    exact, content = defaultdict(list), defaultdict(list)
    for i in infos:
        exact[i.sha256].append(i.path)
        if i.content_hash:
            content[i.content_hash].append(i.path)
    return {
        "exact": sorted(sorted(v) for v in exact.values() if len(v) > 1),
        "content": sorted(sorted(v) for v in content.values() if len(v) > 1),
    }


def summarize(infos: list[MidiInfo]) -> dict:
    ok = [i for i in infos if i.status in ("ok", "suspect")]
    status = defaultdict(int)
    for i in infos:
        status[i.status] += 1
    ts = defaultdict(int)
    for i in ok:
        for t in i.time_signatures:
            ts[t] += 1

    def rng(vals):
        vals = [v for v in vals if v is not None]
        return {"min": min(vals), "max": max(vals), "mean": round(statistics.fmean(vals), 3)} if vals else None

    return {
        "files": len(infos),
        "status": dict(status),
        "total_hours": round(sum(i.duration_s or 0 for i in ok) / 3600, 2),
        "total_notes": sum(i.n_notes or 0 for i in ok),
        "duration_s": rng([i.duration_s for i in ok]),
        "notes_per_file": rng([i.n_notes for i in ok]),
        "pitch_min": min((i.pitch_min for i in ok if i.pitch_min is not None), default=None),
        "pitch_max": max((i.pitch_max for i in ok if i.pitch_max is not None), default=None),
        "velocity_mean": rng([i.velocity_mean for i in ok]),
        "tempo_qpm_first": rng([i.tempo_qpm_first for i in ok]),
        "max_polyphony": rng([i.max_polyphony for i in ok]),
        "time_signatures": dict(sorted(ts.items(), key=lambda kv: -kv[1])),
        "programs": sorted({p for i in ok for p in i.programs}),
        "files_with_drums": sum(bool(i.has_drums) for i in ok),
        "suspect_reasons": _count_reasons(infos),
    }


def _count_reasons(infos: list[MidiInfo]) -> dict[str, int]:
    c: dict[str, int] = defaultdict(int)
    for i in infos:
        for r in i.reasons:
            c[r] += 1
    return dict(c)
