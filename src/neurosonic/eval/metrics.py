"""Tokenizer-independent music metrics on note arrays.

A note array is float64 of shape (N, 4): columns = onset_s, duration_s, pitch, velocity.

None of these metrics measures "musical quality" on its own. They answer narrower questions:
* validity        - is the output well-formed and playable (range, durations, polyphony)?
* statistics      - how close are pitch/rhythm/dynamics distributions to real held-out music
                    (overlap area of histograms, in the spirit of Yang & Lerch 2020)?
* repetition      - is a piece stuck in loops (repeated n-grams) or structureless (none at all)?
* diversity       - do different samples differ from each other?
* copying         - how much is copied verbatim from training data (pitch-interval n-grams)?
Listening tests remain necessary.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

ONSET, DUR, PITCH, VEL = range(4)
PIANO_LOW, PIANO_HIGH = 21, 108

# Fixed bins so histograms from different sources are always comparable.
BINS = {
    "pitch": np.arange(0, 129) - 0.5,
    "pitch_class": np.arange(0, 13) - 0.5,
    "duration": np.concatenate([[0], np.geomspace(0.01, 8, 40), [np.inf]]),
    "ioi": np.concatenate([[-1e-9, 1e-3], np.geomspace(0.002, 4, 40), [np.inf]]),
    "velocity": np.linspace(0, 128, 33),
    "interval": np.arange(-24, 26) - 0.5,
}


def as_notes(notes) -> np.ndarray:
    a = np.asarray(notes, dtype=np.float64).reshape(-1, 4)
    return a[np.lexsort((a[:, PITCH], a[:, ONSET]))] if len(a) else a


def _hist(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(np.clip(values, bins[0], None), bins=bins)
    s = h.sum()
    return h / s if s else h.astype(np.float64)


def melody_line(notes: np.ndarray) -> np.ndarray:
    """Highest pitch per onset (skyline). Crude, but a stable proxy for melodic contour."""
    if not len(notes):
        return np.zeros(0)
    out, last_t, best = [], None, -1
    for t, p in zip(notes[:, ONSET], notes[:, PITCH], strict=True):
        if last_t is None or t - last_t > 1e-3:
            if last_t is not None:
                out.append(best)
            last_t, best = t, p
        else:
            best = max(best, p)
    out.append(best)
    return np.asarray(out)


def histograms(notes) -> dict[str, np.ndarray]:
    n = as_notes(notes)
    onsets = np.unique(np.round(n[:, ONSET], 3)) if len(n) else np.zeros(0)
    mel = melody_line(n)
    return {
        "pitch": _hist(n[:, PITCH], BINS["pitch"]),
        "pitch_class": _hist(n[:, PITCH] % 12, BINS["pitch_class"]),
        "duration": _hist(n[:, DUR], BINS["duration"]),
        "ioi": _hist(np.diff(onsets), BINS["ioi"]),
        "velocity": _hist(n[:, VEL], BINS["velocity"]),
        "interval": _hist(np.clip(np.diff(mel), -24, 24), BINS["interval"]),
    }


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) if len(p) else 0.0


def overlap_area(p: np.ndarray, q: np.ndarray) -> float:
    """1.0 = identical distributions, 0.0 = disjoint."""
    return float(np.minimum(p, q).sum())


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits, in [0, 1]."""
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def polyphony_profile(notes: np.ndarray, frame_s: float = 0.05) -> np.ndarray:
    if not len(notes):
        return np.zeros(0, dtype=int)
    end = float((notes[:, ONSET] + notes[:, DUR]).max())
    nf = math.ceil(end / frame_s) + 1
    diff = np.zeros(nf + 1, dtype=np.int64)
    s = np.floor(notes[:, ONSET] / frame_s).astype(int)
    e = np.maximum(np.ceil((notes[:, ONSET] + notes[:, DUR]) / frame_s).astype(int), s + 1)
    np.add.at(diff, s, 1)
    np.add.at(diff, np.minimum(e, nf), -1)
    return np.cumsum(diff)[:nf]


def ngram_repetition(seq: np.ndarray, n: int) -> float:
    """Fraction of n-grams that are repeats of an earlier n-gram (0 = none repeated)."""
    if len(seq) < n:
        return 0.0
    grams = [tuple(seq[i: i + n]) for i in range(len(seq) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def longest_repeat_fraction(seq: np.ndarray, max_check: int = 4000) -> float:
    """Length of the longest contiguous block that occurs at least twice, divided by the sequence
    length. Values near 0.5 mean the piece is mostly one block played twice; a loop gives ~1."""
    a = np.asarray(seq[:max_check])
    n = len(a)
    if n < 2:
        return 0.0
    best = 0
    for shift in range(1, n):          # n vectorized passes, each O(n)
        if shift <= best:
            continue                   # a run at this shift is capped at `shift` <= best
        eq = a[:-shift] == a[shift:]
        if not eq.any():
            continue
        d = np.diff(np.concatenate(([0], eq.astype(np.int8), [0])))
        longest = int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())
        best = max(best, min(longest, shift))  # occurrences must not overlap
    return best / n


def features(notes) -> dict:
    n = as_notes(notes)
    if not len(n):
        return {"n_notes": 0}
    h = histograms(n)
    poly = polyphony_profile(n)
    mel = melody_line(n)
    intervals = np.diff(mel)
    end = float((n[:, ONSET] + n[:, DUR]).max())
    return {
        "n_notes": len(n),
        "duration_s": round(end, 3),
        "notes_per_s": round(len(n) / max(end, 1e-6), 3),
        "pitch_mean": round(float(n[:, PITCH].mean()), 2),
        "pitch_std": round(float(n[:, PITCH].std()), 2),
        "pitch_range": int(n[:, PITCH].max() - n[:, PITCH].min()),
        "pitch_class_entropy": round(entropy(h["pitch_class"]), 4),
        "unique_pitches": len(np.unique(n[:, PITCH])),
        "duration_median_s": round(float(np.median(n[:, DUR])), 4),
        "velocity_mean": round(float(n[:, VEL].mean()), 2),
        "velocity_std": round(float(n[:, VEL].std()), 2),
        "polyphony_mean": round(float(poly[poly > 0].mean()) if (poly > 0).any() else 0.0, 3),
        "polyphony_max": int(poly.max()),
        "silence_ratio": round(float((poly == 0).mean()), 4),
        "melodic_interval_mean_abs": round(float(np.abs(intervals).mean()) if len(intervals) else 0.0, 3),
        "repetition_4gram": round(ngram_repetition(n[:, PITCH], 4), 4),
        "repetition_8gram": round(ngram_repetition(n[:, PITCH], 8), 4),
        "longest_repeat_fraction": round(longest_repeat_fraction(n[:, PITCH]), 4),
    }


def validity(notes, max_polyphony: int = 24) -> dict:
    n = as_notes(notes)
    if not len(n):
        return {"valid": False, "reasons": ["no_notes"], "n_notes": 0}
    reasons = []
    out_of_range = float(((n[:, PITCH] < PIANO_LOW) | (n[:, PITCH] > PIANO_HIGH)).mean())
    zero_dur = float((n[:, DUR] <= 0).mean())
    bad_vel = float(((n[:, VEL] < 1) | (n[:, VEL] > 127)).mean())
    poly_max = int(polyphony_profile(n).max())
    if out_of_range > 0:
        reasons.append("pitch_outside_piano_range")
    if zero_dur > 0:
        reasons.append("zero_duration_notes")
    if bad_vel > 0:
        reasons.append("velocity_out_of_range")
    if poly_max > max_polyphony:
        reasons.append("excessive_polyphony")
    return {"valid": not reasons, "reasons": reasons, "n_notes": len(n),
            "frac_out_of_piano_range": out_of_range, "frac_zero_duration": zero_dur,
            "frac_bad_velocity": bad_vel, "polyphony_max": poly_max}


def pooled_histograms(note_sets) -> dict[str, np.ndarray]:
    """Note-weighted pooled histograms across many pieces."""
    keys = list(BINS)
    acc = {k: np.zeros(len(BINS[k]) - 1) for k in keys}
    for notes in note_sets:
        n = as_notes(notes)
        if not len(n):
            continue
        for k, h in histograms(n).items():
            acc[k] += h * len(n)
    return {k: (v / v.sum() if v.sum() else v) for k, v in acc.items()}


def compare_distributions(generated, reference) -> dict:
    g, r = pooled_histograms(generated), pooled_histograms(reference)
    return {k: {"overlap_area": round(overlap_area(g[k], r[k]), 4),
                "js_divergence": round(js_divergence(g[k], r[k]), 4)} for k in BINS}


def diversity(note_sets, n: int = 4) -> dict:
    """Between-sample diversity: mean pairwise JS divergence of pitch-class histograms and the
    fraction of distinct pitch n-grams across all samples (1.0 = no n-gram shared or repeated)."""
    sets = [as_notes(x) for x in note_sets if len(as_notes(x))]
    if len(sets) < 2:
        return {"samples": len(sets)}
    pcs = [histograms(s)["pitch_class"] for s in sets]
    pair = [js_divergence(a, b) for a, b in itertools.combinations(pcs, 2)]
    grams = [tuple(s[i: i + n, PITCH]) for s in sets for i in range(len(s) - n + 1)]
    return {"samples": len(sets), "pairwise_pitch_class_js_mean": round(float(np.mean(pair)), 4),
            f"distinct_{n}gram_ratio": round(len(set(grams)) / max(len(grams), 1), 4)}


def longest_alternation(notes) -> int:
    """Longest stretch, in melody notes, where the melody alternates between two pitches (a trill
    or tremolo: intervals +a, -a, +a, ...). Real music has short trills; a stuck model has long ones."""
    mel = melody_line(as_notes(notes))
    iv = np.diff(mel)
    best = run = 0
    for i in range(1, len(iv)):
        run = run + 1 if iv[i] != 0 and iv[i] == -iv[i - 1] else 0
        best = max(best, run)
    return best + 2 if best else 0     # r alternation checks span r + 1 intervals = r + 2 notes


def melody_ngrams(notes, n: int = 12) -> np.ndarray:
    """Hashes of the melody line's pitch-interval n-grams (transposition-invariant), in order."""
    mel = melody_line(as_notes(notes))
    iv = np.clip(np.diff(mel), -64, 63).astype(np.int64) + 64   # 0..127
    if len(iv) < n:
        return np.zeros(0, dtype=np.int64)
    # polynomial rolling hash, wraps in int64 - collisions are negligible at this scale
    base = np.int64(1_000_003)
    h = np.zeros(len(iv) - n + 1, dtype=np.int64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * base + iv[k: len(iv) - n + 1 + k]
    return h


class NgramIndex:
    """Index of melodic pitch-interval n-grams from training pieces, for copy detection.

    Interval n-grams are transposition-invariant, so a transposed copy is still detected.
    Stored as a sorted int64 hash array (memory ~8 bytes per n-gram).
    """

    def __init__(self, n: int = 12):
        self.n = n
        self._hashes = np.zeros(0, dtype=np.int64)

    def _grams(self, notes) -> np.ndarray:
        return melody_ngrams(notes, self.n)

    def add(self, note_sets) -> None:
        parts = [self._hashes] + [self._grams(x) for x in note_sets]
        self._hashes = np.unique(np.concatenate(parts))

    def add_grams(self, gram_arrays) -> None:
        """Add precomputed melody_ngrams arrays (same n)."""
        self._hashes = np.unique(np.concatenate([self._hashes, *[np.asarray(g, np.int64) for g in gram_arrays]]))

    def __len__(self) -> int:
        return len(self._hashes)

    def copied_fraction(self, notes) -> dict:
        g = self._grams(notes)
        if not len(g) or not len(self._hashes):
            return {"ngrams": len(g), "copied_fraction": 0.0, "longest_copied_run_notes": 0}
        pos = np.searchsorted(self._hashes, g)
        hit = (pos < len(self._hashes)) & (self._hashes[np.minimum(pos, len(self._hashes) - 1)] == g)
        longest = run = 0
        for h in hit:
            run = run + 1 if h else 0
            longest = max(longest, run)
        # r consecutive matching interval n-grams span r + n - 1 intervals = r + n melody notes
        return {"ngrams": len(g), "copied_fraction": round(float(hit.mean()), 4),
                "longest_copied_run_notes": int(longest + self.n) if longest else 0}
