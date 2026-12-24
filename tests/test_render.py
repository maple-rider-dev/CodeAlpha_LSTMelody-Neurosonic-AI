import wave

import numpy as np
import pytest

from neurosonic.render import audio


def _write_wav(path, samples: np.ndarray, sr=8000, ch=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def test_waveform_peaks_of_sine(tmp_path):
    sr = 8000
    t = np.arange(sr) / sr
    _write_wav(tmp_path / "s.wav", 0.5 * np.sin(2 * np.pi * 440 * t), sr)
    p = audio.waveform_peaks(tmp_path / "s.wav", buckets=100)
    assert p["duration_s"] == pytest.approx(1.0)
    assert len(p["min"]) == len(p["max"]) == 100
    assert p["peak"] == pytest.approx(0.5, abs=0.01)
    assert p["rms"] == pytest.approx(0.5 / np.sqrt(2), abs=0.01)


def test_stereo_is_mixed(tmp_path):
    inter = np.stack([np.full(100, 0.5), np.full(100, -0.5)], axis=1).reshape(-1)
    _write_wav(tmp_path / "st.wav", inter, ch=2)
    samples, _ = audio.read_wav(tmp_path / "st.wav")
    assert samples.shape == (100, 2)
    assert audio.waveform_peaks(tmp_path / "st.wav")["peak"] == pytest.approx(0.0, abs=1e-3)


def test_render_without_fluidsynth_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROSONIC_FLUIDSYNTH_BIN", str(tmp_path / "missing.exe"))
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    with pytest.raises(audio.RenderError, match="FluidSynth not found"):
        audio.render_wav(tmp_path / "x.mid", tmp_path / "x.wav")
    assert audio.render_status()["available"] is False


@pytest.mark.skipif(not audio.render_status()["available"], reason="FluidSynth/SoundFont not installed")
def test_real_render(tmp_path):
    import symusic

    s = symusic.Score(480)
    tr = symusic.Track(program=0)
    tr.notes.append(symusic.Note(0, 480, 60, 90))
    s.tracks.append(tr)
    s.dump_midi(str(tmp_path / "c.mid"))
    out = audio.render_wav(tmp_path / "c.mid", tmp_path / "c.wav")
    assert audio.waveform_peaks(out)["peak"] > 0.01
