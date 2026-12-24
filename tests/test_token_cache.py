import numpy as np
import pytest

from neurosonic.tokenization.cache import TokenSplit, cache_id, write_split


def test_cache_id_changes_with_any_key_component():
    base = cache_id({"a": 1}, "files", "strict")
    assert base == cache_id({"a": 1}, "files", "strict")
    assert base != cache_id({"a": 2}, "files", "strict")
    assert base != cache_id({"a": 1}, "other", "strict")
    assert base != cache_id({"a": 1}, "files", "official")


def test_roundtrip(tmp_path):
    seqs = {"b.mid": [5, 6, 7], "a.mid": [1, 2], "c.mid": []}
    stats = write_split(tmp_path, "train", seqs, vocab_size=10)
    assert stats["files"] == 3 and stats["tokens"] == 5 and stats["dtype"] == "uint16"
    s = TokenSplit.load(tmp_path, "train")
    assert s.ids() == ["a.mid", "b.mid", "c.mid"]
    assert s.sequence(0).tolist() == [1, 2]
    assert s.sequence(1).tolist() == [5, 6, 7]
    assert s.sequence(2).tolist() == []


def test_out_of_range_token_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_split(tmp_path, "train", {"a": [0, 10]}, vocab_size=10)


def test_large_vocab_uses_uint32(tmp_path):
    stats = write_split(tmp_path, "train", {"a": [70000]}, vocab_size=70001)
    assert stats["dtype"] == "uint32"
    assert TokenSplit.load(tmp_path, "train").tokens.dtype == np.uint32
