import pytest

symusic = pytest.importorskip("symusic")
pytest.importorskip("miditok")

from neurosonic.tokenization.base import load_tokenizer  # noqa: E402
from neurosonic.tokenization.miditok_tok import MiditokTokenizer, TokenizerSpec, apply_sustain  # noqa: E402

TPQ = 480


def _score(notes, pedals=()):
    s = symusic.Score(TPQ)
    tr = symusic.Track(program=0)
    for t, d, p in notes:
        tr.notes.append(symusic.Note(t, d, p, 80))
    for t, d in pedals:
        tr.pedals.append(symusic.Pedal(t, d))
    s.tracks.append(tr)
    return s


def _durs(score):
    return {(n.time, n.pitch): n.duration for n in score.tracks[0].notes}


def test_sustain_extends_to_pedal_up():
    s = apply_sustain(_score([(0, 100, 60)], pedals=[(50, 950)]))     # pedal 50..1000
    assert _durs(s)[(0, 60)] == 1000
    assert len(s.tracks[0].pedals) == 0


def test_sustain_cut_by_restrike_of_same_pitch():
    s = apply_sustain(_score([(0, 100, 60), (400, 100, 60)], pedals=[(50, 950)]))
    d = _durs(s)
    assert d[(0, 60)] == 400          # cut where the same key is struck again
    assert d[(400, 60)] == 600        # second strike sustains to pedal-up (1000)


def test_note_released_outside_pedal_unchanged():
    s = apply_sustain(_score([(0, 40, 60), (2000, 100, 62)], pedals=[(50, 950)]))
    d = _durs(s)
    assert d[(0, 60)] == 40 and d[(2000, 62)] == 100


def test_non_monotonic_note_offs():
    # long note ends after later short notes; each note-off must find its own pedal
    s = apply_sustain(_score([(0, 3000, 48), (100, 50, 60), (1100, 50, 64)],
                             pedals=[(120, 380), (1120, 380), (2900, 600)]))
    d = _durs(s)
    assert d[(0, 48)] == 3500         # off at 3000 inside pedal 2900..3500
    assert d[(100, 60)] == 400        # off 150 in pedal 120..500 -> ends at 500
    assert d[(1100, 64)] == 400       # off 1150 in pedal 1120..1500 -> ends at 1500


@pytest.mark.parametrize("kind", ["remi", "tsd"])
def test_roundtrip_preserves_notes(kind, tmp_path):
    tok = MiditokTokenizer(TokenizerSpec(kind=kind))
    notes = [(i * 240, 240, 60 + (i % 12), 80) for i in range(24)]
    s = _score([(t, d, p) for t, d, p, _ in notes])
    ids = tok.encode_score(s)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    out = tok.decode_score(ids).to("second")
    got = sorted((round(n.time, 3), n.pitch) for t in out.tracks for n in t.notes)
    want = sorted((round(t / TPQ * 0.5, 3), p) for t, _, p, _ in notes)   # 120 qpm default
    assert got == want
    assert tok.token_errors(ids) == 0.0


def test_save_load_and_registry(tmp_path):
    import json

    tok = MiditokTokenizer(TokenizerSpec(kind="remi"))
    tok.save(tmp_path)
    (tmp_path / "cache.json").write_text(json.dumps({"tokenizer_type": "remi"}))
    tok2 = load_tokenizer(tmp_path)
    assert tok2.vocab_size == tok.vocab_size and tok2.config()["beat_res"] == tok.config()["beat_res"]
    s = _score([(0, 480, 60), (480, 480, 64)])
    assert tok2.encode_score(s) == tok.encode_score(s)
