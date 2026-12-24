import pytest

symusic = pytest.importorskip("symusic")

from neurosonic.midi_io import load_notes, piano_roll_payload, postprocess_midi  # noqa: E402


def _write(path, n=8, qpm=120.0):
    s = symusic.Score(480)
    s.tempos.append(symusic.Tempo(0, qpm))
    tr = symusic.Track(program=0)
    for i in range(n):
        tr.notes.append(symusic.Note(i * 480, 480, 60 + i, 80))   # one note per beat
    s.tracks.append(tr)
    s.dump_midi(str(path))


def test_load_notes_in_seconds(tmp_path):
    _write(tmp_path / "a.mid")
    n = load_notes(tmp_path / "a.mid")
    assert n.shape == (8, 4)
    assert n[1, 0] == pytest.approx(0.5)          # 120 qpm -> 0.5 s per beat
    assert n[0, 1] == pytest.approx(0.5)


def test_tempo_scale_and_transpose(tmp_path):
    _write(tmp_path / "a.mid")
    postprocess_midi(tmp_path / "a.mid", tmp_path / "b.mid", transpose=-3, tempo_scale=2.0)
    n = load_notes(tmp_path / "b.mid")
    assert n[1, 0] == pytest.approx(0.25)         # twice as fast
    assert n[0, 2] == 57


def test_truncate(tmp_path):
    _write(tmp_path / "a.mid")                     # 8 beats = 4 s
    postprocess_midi(tmp_path / "a.mid", tmp_path / "c.mid", max_seconds=1.6)
    n = load_notes(tmp_path / "c.mid")
    assert len(n) == 4                             # onsets 0, .5, 1.0, 1.5
    assert (n[:, 0] + n[:, 1]).max() <= 1.6 + 1e-3


def test_invalid_params(tmp_path):
    _write(tmp_path / "a.mid")
    with pytest.raises(ValueError):
        postprocess_midi(tmp_path / "a.mid", tmp_path / "d.mid", tempo_scale=10)
    with pytest.raises(ValueError):
        postprocess_midi(tmp_path / "a.mid", tmp_path / "d.mid", transpose=50)


def test_piano_roll_payload(tmp_path):
    _write(tmp_path / "a.mid")
    p = piano_roll_payload(tmp_path / "a.mid")
    assert len(p["notes"]) == 8 and p["tracks"][0]["notes"] == 8
    assert p["duration_s"] == pytest.approx(4.0)
    assert p["tempos"][0]["qpm"] == pytest.approx(120.0)
