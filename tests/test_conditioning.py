"""Multi-instrument tokenizer, conditioning prefixes, prefix-aware windows and transposition."""

import numpy as np
import pytest
import torch

symusic = pytest.importorskip("symusic")
pytest.importorskip("miditok")

from neurosonic.tokenization.cache import write_cache_meta, write_split
from neurosonic.tokenization.miditok_tok import COND_END, MiditokTokenizer, TokenizerSpec
from neurosonic.training.dataset import IGNORE_INDEX, RandomWindowDataset, SequentialWindowDataset

CONTROLS = ["style:lakh", "inst:piano", "inst:bass", "inst:drums", COND_END]


def _spec():
    return TokenizerSpec(merge_tracks=False, sustain_to_duration=False, use_programs=True,
                         use_tempos=True, use_time_signatures=True, control_tokens=CONTROLS)


def _band(tpq=480) -> "symusic.Score":
    s = symusic.Score(tpq)
    s.tempos.append(symusic.Tempo(0, 100.0))
    s.time_signatures.append(symusic.TimeSignature(0, 4, 4))
    for prog, drum, pitches in ((0, False, (60, 64, 67)), (33, False, (36, 43)), (0, True, (36, 38, 42))):
        t = symusic.Track(program=prog, is_drum=drum)
        for k in range(16):
            for p in pitches:
                t.notes.append(symusic.Note(k * tpq // 2, tpq // 2, p, 90))
        s.tracks.append(t)
    return s


def test_prefix_controls_roundtrip_and_programs():
    tok = MiditokTokenizer(_spec())
    ids, P = tok.encode_with_prefix(_band(), ["style:lakh", "inst:piano", "inst:bass", "inst:drums"])
    assert P == 6 and ids[0] == tok.bos_id and ids[P - 1] == tok.control_ids[COND_END]
    assert all(i >= tok.base_vocab_size for i in ids[1:P]) and ids[-1] == tok.eos_id
    out = tok.decode_score(ids)
    progs = {(t.program, t.is_drum) for t in out.tracks if len(t.notes)}
    assert progs == {(0, False), (33, False), (0, True)}
    assert sum(len(t.notes) for t in out.tracks) == 16 * 8
    with pytest.raises(KeyError):
        tok.prefix_ids(["inst:kazoo"])


def test_default_spec_dict_unchanged():
    # new fields at their defaults must not change the dict that cache ids hash
    assert set(TokenizerSpec().to_dict()) == {"kind", "beat_res", "num_velocities", "pitch_range",
                                              "sustain_to_duration", "merge_tracks"}
    with pytest.raises(ValueError):
        MiditokTokenizer(TokenizerSpec(use_programs=True))            # needs merge_tracks=False


def test_pitch_table_excludes_drums():
    tok = MiditokTokenizer(_spec())
    of_id, to_id = tok.pitch_table()
    assert min(to_id) == 21 and max(to_id) == 109       # miditok range is inclusive
    drum_ids = [i for n, i in tok.tok.vocab.items() if n.startswith("PitchDrum_")]
    assert drum_ids and all(of_id[i] == -1 for i in drum_ids)


def _cache(tmp_path, tok, n_files=4):
    seqs, prefix = {}, {}
    for k in range(n_files):
        ids, P = tok.encode_with_prefix(_band(), ["style:lakh", "inst:piano"])
        seqs[f"lakh:f{k}"], prefix[f"lakh:f{k}"] = ids, P
    d = tmp_path / "cache"
    for split in ("train", "validation"):
        write_split(d, split, seqs, tok.vocab_size, prefix)
    write_cache_meta(d, {"vocab_size": tok.vocab_size, "pad_id": tok.pad_id, "tokenizer_type": "remi"})
    tok.save(d)
    return d, seqs, prefix


def test_windows_start_with_the_prefix_and_ignore_its_targets(tmp_path):
    tok = MiditokTokenizer(_spec())
    d, seqs, prefix = _cache(tmp_path, tok)
    P = prefix["lakh:f0"]
    pre = seqs["lakh:f0"][:P]
    ds = RandomWindowDataset(d, "train", 24, 50, seed=3, pad_id=tok.pad_id)
    for i in range(50):
        x, y = ds[i]
        assert x[:P].tolist() == pre
        assert (y[: P - 1] == IGNORE_INDEX).all() and (y[P - 1] != IGNORE_INDEX)
    val = SequentialWindowDataset(d, "validation", 24, tok.pad_id)
    body = len(seqs["lakh:f0"]) - P
    per_file = len(range(0, body, 25 - P))
    assert len(val) == per_file * len(seqs)
    # consecutive windows tile the body: each body token is a target exactly once
    targets = [t for k in range(per_file) for t in val[k][1].tolist() if t != IGNORE_INDEX]
    assert targets == seqs["lakh:f0"][P:]


def test_transposition_moves_pitched_notes_only_and_stays_in_range(tmp_path):
    tok = MiditokTokenizer(_spec())
    d, _, _ = _cache(tmp_path, tok)
    of_id, to_id = tok.pitch_table()
    plain = RandomWindowDataset(d, "train", 64, 40, seed=5, pad_id=tok.pad_id)
    aug = RandomWindowDataset(d, "train", 64, 40, seed=5, pad_id=tok.pad_id, transpose=6,
                              pitch_of=of_id, pitch_to=to_id)
    of = np.asarray(of_id)
    shifts = set()
    for i in range(40):
        a, b = plain[i][0].numpy(), aug[i][0].numpy()
        assert torch.equal(aug[i][0], aug[i][0])                       # deterministic
        moved = a != b
        assert (of[a[moved]] >= 0).all()                               # only pitch tokens change
        pa, pb = of[a], of[b]
        m = pa >= 0
        if m.any():
            s = set((pb[m] - pa[m]).tolist())
            assert len(s) == 1                                         # one interval per window
            shifts |= s
            assert (pb[m] >= 21).all() and (pb[m] <= 109).all()
    assert len(shifts) > 3 and max(abs(s) for s in shifts) <= 6


def test_source_weights_change_sampling(tmp_path):
    tok = MiditokTokenizer(_spec())
    ids, P = tok.encode_with_prefix(_band(), ["style:lakh"])
    seqs = {"a:1": ids, "b:1": ids}
    d = tmp_path / "w"
    write_split(d, "train", seqs, tok.vocab_size, {"a:1": P, "b:1": P})
    ds = RandomWindowDataset(d, "train", 16, 10, seed=0, pad_id=tok.pad_id, source_weights={"a": 9.0})
    assert ds.cdf[0] == pytest.approx(0.9)


def test_instrument_controls_and_scores():
    from neurosonic.tokenization import conditioning as cond

    tok = MiditokTokenizer(_spec())
    ids, P = tok.encode_with_prefix(_band(), cond.instrument_controls(_band()))
    assert cond.instrument_controls(_band()) == ["inst:piano", "inst:bass", "inst:drums"]
    names = cond.controls_in(tok, ids[:P])
    assert names[-1] == COND_END and cond.group(names) == {"inst": ["piano", "bass", "drums"]}
    # decoding the tokens recovers the same families
    assert set(cond.instrument_controls(tok.decode_score(ids))) == {"inst:piano", "inst:bass", "inst:drums"}
    r = cond.set_scores([{"a", "b"}, {"c"}], [{"a"}, {"c", "d"}])
    assert (r["precision"], r["recall"], r["exact_match"]) == (round(2 / 3, 4), round(2 / 3, 4), 0.0)


def test_sequential_source_filter(tmp_path):
    tok = MiditokTokenizer(_spec())
    ids, P = tok.encode_with_prefix(_band(), ["style:lakh"])
    write_split(tmp_path, "validation", {"lakh:a": ids, "maestro:b": ids, "maestro:c": ids},
                tok.vocab_size, {"lakh:a": P, "maestro:b": P, "maestro:c": P})
    full = SequentialWindowDataset(tmp_path, "validation", 32, tok.pad_id)
    lakh = SequentialWindowDataset(tmp_path, "validation", 32, tok.pad_id, source="lakh")
    maestro = SequentialWindowDataset(tmp_path, "validation", 32, tok.pad_id, source="maestro")
    assert len(lakh) * 3 == len(full) and len(maestro) == 2 * len(lakh)
