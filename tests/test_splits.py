import pytest

from neurosonic.data.splits import (
    SplitItem,
    check_disjoint,
    composition_key,
    normalize_key,
    strict_split,
)


def test_normalize_key_ignores_case_accents_punctuation():
    assert normalize_key("Der Erlkönig, Op. 1!") == normalize_key("der erlkonig op 1")


def test_strict_split_drops_lower_priority_duplicates():
    items = [
        SplitItem("a", "g1", "train"),
        SplitItem("b", "g1", "test"),
        SplitItem("c", "g2", "train"),
        SplitItem("d", "g2", "validation"),
        SplitItem("e", "g3", "validation"),
        SplitItem("f", "g3", "test"),
        SplitItem("g", "g4", "train"),
    ]
    r = strict_split(items)
    assert r.assignment == {"b": "test", "d": "validation", "f": "test", "g": "train"}
    assert set(r.dropped) == {"a", "c", "e"}
    assert r.conflicting_groups["g1"] == ["test", "train"]
    groups = {it.id: it.group for it in items}
    assert check_disjoint(r.assignment, groups) == []


def test_strict_split_never_changes_a_files_split():
    items = [SplitItem(str(i), f"g{i % 3}", s) for i, s in enumerate(["train", "test", "validation"] * 4)]
    r = strict_split(items)
    official = {it.id: it.split for it in items}
    assert all(official[k] == v for k, v in r.assignment.items())


def test_check_disjoint_detects_leak():
    assert check_disjoint({"a": "train", "b": "test"}, {"a": "g", "b": "g"}) == ["g"]


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        strict_split([SplitItem("a", "g", "holdout")])


def test_composition_key_combines_composer_and_title():
    assert composition_key("Mozart", "K280") != composition_key("Haydn", "K280")
