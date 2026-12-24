"""Leakage-aware train/validation/test splits.

Two split schemes are produced for every dataset:

* ``official`` - the dataset authors' split, unchanged (for comparability with published work).
* ``strict``   - composition-disjoint: no (composer, title) group appears in more than one split.

Strict is derived from official by *dropping* conflicting files, never by moving them, using the
priority test > validation > train. That keeps the official test set intact; only validation files
whose composition is also in test, and train files whose composition is in validation or test, are
removed. Matching is on normalized composer + title strings, so it is a conservative lower bound
on true overlap (e.g. differently spelled titles of the same work are not caught).
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

SPLITS = ("train", "validation", "test")
_PRIORITY = {"test": 0, "validation": 1, "train": 2}


def normalize_key(text: str) -> str:
    """Case/accent/punctuation-insensitive key for grouping compositions."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def composition_key(composer: str, title: str) -> str:
    return f"{normalize_key(composer)}::{normalize_key(title)}"


@dataclass(frozen=True)
class SplitItem:
    id: str          # stable file identifier (relative path)
    group: str       # composition key
    split: str       # official split


@dataclass
class StrictSplitResult:
    assignment: dict[str, str]                 # id -> split, only for kept files
    dropped: dict[str, str]                    # id -> reason
    conflicting_groups: dict[str, list[str]]   # group -> official splits it appeared in


def strict_split(items: list[SplitItem]) -> StrictSplitResult:
    for it in items:
        if it.split not in _PRIORITY:
            raise ValueError(f"unknown split {it.split!r} for {it.id}")
    by_group: dict[str, set[str]] = defaultdict(set)
    for it in items:
        by_group[it.group].add(it.split)

    assignment: dict[str, str] = {}
    dropped: dict[str, str] = {}
    for it in items:
        winner = min(by_group[it.group], key=_PRIORITY.__getitem__)
        if it.split == winner:
            assignment[it.id] = it.split
        else:
            dropped[it.id] = f"composition also in {winner}"
    conflicts = {g: sorted(s, key=_PRIORITY.__getitem__) for g, s in by_group.items() if len(s) > 1}
    return StrictSplitResult(assignment, dropped, conflicts)


def check_disjoint(assignment: dict[str, str], groups: dict[str, str]) -> list[str]:
    """Return composition groups that occur in more than one split (empty list == leak-free)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for item_id, split in assignment.items():
        seen[groups[item_id]].add(split)
    return sorted(g for g, s in seen.items() if len(s) > 1)
