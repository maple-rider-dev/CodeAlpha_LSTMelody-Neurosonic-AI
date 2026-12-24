import os
from pathlib import Path

import pytest

from neurosonic.data.maestro import (
    MaestroError,
    build_splits,
    load_metadata,
    reconcile_files,
)
from neurosonic.data.splits import check_disjoint

HEADER = "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n"


def _write(root: Path, rows: list[str]) -> None:
    (root / "maestro-v3.0.0.csv").write_text(HEADER + "".join(rows), encoding="utf-8")


def test_load_and_reconcile(tmp_path):
    _write(tmp_path, [
        "Mozart,Sonata K280,train,2004,2004/a.midi,2004/a.wav,10.5\n",
        "Mozart,Sonata K280,test,2006,2006/b.midi,2006/b.wav,12.0\n",
        "Bach,Prelude,validation,2006,2006/c.midi,2006/c.wav,3.0\n",
    ])
    (tmp_path / "2004").mkdir()
    (tmp_path / "2006").mkdir()
    (tmp_path / "2004" / "a.midi").write_bytes(b"MThd")
    (tmp_path / "2006" / "b.midi").write_bytes(b"MThd")
    (tmp_path / "2006" / "extra.mid").write_bytes(b"MThd")

    entries = load_metadata(tmp_path)
    assert len(entries) == 3 and entries[0].duration_s == 10.5
    rec = reconcile_files(tmp_path, entries)
    assert rec == {"missing": ["2006/c.midi"], "unlisted": ["2006/extra.mid"]}

    s = build_splits(entries)
    assert s["official"]["2004/a.midi"] == "train"
    assert "2004/a.midi" not in s["strict"]
    assert s["strict"]["2006/b.midi"] == "test"
    groups = {e.midi: e.group for e in entries}
    assert check_disjoint(s["strict"], groups) == []
    assert check_disjoint(s["official"], groups) != []


def test_missing_column_rejected(tmp_path):
    (tmp_path / "maestro-v3.0.0.csv").write_text("midi_filename,split\nx.midi,train\n", encoding="utf-8")
    with pytest.raises(MaestroError):
        load_metadata(tmp_path)


def test_bad_split_rejected(tmp_path):
    _write(tmp_path, ["A,B,holdout,2004,a.midi,a.wav,1\n"])
    with pytest.raises(MaestroError):
        load_metadata(tmp_path)


MAESTRO_DIR = Path(__file__).resolve().parents[1] / os.environ.get(
    "NEUROSONIC_MAESTRO_DIR", "maestro-v3.0.0"
)


@pytest.mark.skipif(not MAESTRO_DIR.exists(), reason="MAESTRO not present locally")
def test_real_maestro_strict_split_is_leak_free():
    entries = load_metadata(MAESTRO_DIR)
    assert len(entries) == 1276
    assert reconcile_files(MAESTRO_DIR, entries) == {"missing": [], "unlisted": []}
    s = build_splits(entries)
    groups = {e.midi: e.group for e in entries}
    assert check_disjoint(s["strict"], groups) == []
    # official test set is preserved exactly in strict
    assert {k for k, v in s["official"].items() if v == "test"} == {
        k for k, v in s["strict"].items() if v == "test"
    }
