"""Render MIDI to WAV with the FluidSynth command-line program.

FluidSynth and a SoundFont are external, user-installed dependencies. Their locations come from
NEUROSONIC_FLUIDSYNTH_BIN / NEUROSONIC_SOUNDFONT (see .env.example) or the PATH. Nothing here
downloads anything.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from ..envfile import resolve


class RenderError(RuntimeError):
    pass


def find_fluidsynth() -> str | None:
    p = resolve(os.environ.get("NEUROSONIC_FLUIDSYNTH_BIN"))
    if p and p.is_file():
        return str(p)
    return shutil.which("fluidsynth")


def find_soundfont() -> str | None:
    p = resolve(os.environ.get("NEUROSONIC_SOUNDFONT"))
    return str(p) if p and p.is_file() else None


def render_status() -> dict:
    fs, sf = find_fluidsynth(), find_soundfont()
    return {"available": bool(fs and sf), "fluidsynth": fs, "soundfont": sf}


def render_wav(midi_path: str | Path, wav_path: str | Path, soundfont: str | None = None,
               sample_rate: int = 44100, gain: float = 0.6, timeout_s: int = 300) -> Path:
    fs = find_fluidsynth()
    sf = soundfont or find_soundfont()
    if not fs:
        raise RenderError("FluidSynth not found (set NEUROSONIC_FLUIDSYNTH_BIN or add it to PATH)")
    if not sf or not Path(sf).is_file():
        raise RenderError("SoundFont not found (set NEUROSONIC_SOUNDFONT)")
    midi_path, wav_path = Path(midi_path), Path(wav_path)
    if not midi_path.is_file():
        raise RenderError(f"MIDI file not found: {midi_path}")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [fs, "-ni", "-q", "-g", str(gain), "-r", str(sample_rate), "-T", "wav",
           "-F", str(wav_path), str(sf), str(midi_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as e:
        raise RenderError(f"FluidSynth timed out after {timeout_s}s") from e
    if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
        raise RenderError(f"FluidSynth failed (code {proc.returncode}): {proc.stderr.strip()[:500]}")
    return wav_path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Return (samples float32 in [-1, 1], shape (n, channels)), sample_rate). 16/24/32-bit PCM."""
    with wave.open(str(path), "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        ints = np.where(ints & 0x800000, ints - (1 << 24), ints)
        a = ints.astype(np.float32) / (1 << 23)
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / (1 << 31)
    else:
        raise RenderError(f"unsupported sample width {width}")
    return a.reshape(-1, ch), sr


def waveform_peaks(path: str | Path, buckets: int = 1000) -> dict:
    """Downsampled min/max envelope (mono mix) for drawing a waveform in the UI."""
    samples, sr = read_wav(path)
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    n = len(mono)
    if n == 0:
        return {"sample_rate": sr, "duration_s": 0.0, "min": [], "max": [], "rms": 0.0}
    buckets = max(1, min(buckets, n))
    edges = np.linspace(0, n, buckets + 1).astype(int)
    mins = np.minimum.reduceat(mono, edges[:-1])
    maxs = np.maximum.reduceat(mono, edges[:-1])
    return {"sample_rate": sr, "duration_s": round(n / sr, 3),
            "min": np.round(mins, 4).tolist(), "max": np.round(maxs, 4).tolist(),
            "rms": round(float(np.sqrt(np.mean(mono ** 2))), 5),
            "peak": round(float(np.abs(mono).max()), 5)}
