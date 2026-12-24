"""Near-duplicate detection across splits by shared melody n-grams.

Names miss many duplicates: the same song transcribed twice under different titles, or a classical
piece that is in both Lakh and MAESTRO. Each file is reduced to the set of its melody-line interval
n-grams (``eval.metrics.melody_ngrams``, transposition-invariant). For every query file, the score is
the largest fraction of its n-grams found in any *single* reference file.

N-grams that occur in many files (repeated notes, scales, common riffs) say nothing about identity
and would make unrelated songs look similar, so n-grams with a document frequency above ``max_df``
are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Match:
    query: str
    reference: str
    shared_fraction: float   # of the query's informative n-grams
    shared: int


class NgramSets:
    """Unique n-gram hashes per file, plus document frequencies across everything added."""

    def __init__(self):
        self.ids: list[str] = []
        self.sets: list[np.ndarray] = []

    def add(self, file_id: str, grams: np.ndarray) -> None:
        self.ids.append(file_id)
        self.sets.append(np.unique(grams.astype(np.int64)))

    def stopgrams(self, max_df: int) -> np.ndarray:
        if not self.sets:
            return np.zeros(0, dtype=np.int64)
        allg, counts = np.unique(np.concatenate(self.sets), return_counts=True)
        return allg[counts > max_df]


def best_matches(queries: dict[str, np.ndarray], references: dict[str, np.ndarray],
                 stop: np.ndarray, min_ngrams: int = 20) -> list[Match]:
    """For each query, its reference with the most shared n-grams (ignoring `stop`).

    Queries with fewer than `min_ngrams` informative n-grams are skipped (too short to judge)."""
    ref_ids = list(references)
    if not ref_ids:
        return []
    kept = [np.setdiff1d(references[r], stop, assume_unique=True) for r in ref_ids]
    h = np.concatenate(kept)
    f = np.concatenate([np.full(len(k), i, dtype=np.int32) for i, k in enumerate(kept)])
    order = np.argsort(h, kind="stable")
    h, f = h[order], f[order]
    out = []
    for q, grams in queries.items():
        g = np.setdiff1d(grams, stop, assume_unique=True)
        if len(g) < min_ngrams:
            continue
        lo = np.searchsorted(h, g, "left")
        hi = np.searchsorted(h, g, "right")
        lengths = hi - lo
        total = int(lengths.sum())
        if total == 0:
            continue
        starts = np.repeat(lo, lengths)
        offsets = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        counts = np.bincount(f[starts + offsets], minlength=len(ref_ids))
        best = int(counts.argmax())
        out.append(Match(q, ref_ids[best], round(counts[best] / len(g), 4), int(counts[best])))
    return out
