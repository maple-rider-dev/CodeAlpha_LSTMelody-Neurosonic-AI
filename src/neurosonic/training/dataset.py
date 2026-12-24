"""Window datasets over a token cache.

Both datasets open the memory-mapped cache lazily, so they pickle cheaply into DataLoader workers
(Windows uses `spawn`, which pickles the dataset).

* RandomWindowDataset  - training. Item i of epoch e is a pure function of (seed, e, i): a file is
  drawn with probability proportional to its length (so every token is roughly equally likely),
  then a random window inside it. Determinism makes mid-epoch resume exact.
* SequentialWindowDataset - evaluation. Fixed, non-overlapping windows; optionally capped by
  taking evenly spaced windows, so the validation set never changes between epochs or runs.

Targets at padding positions are IGNORE_INDEX so they never contribute to the loss.

Conditioned caches (index entries with ``prefix``): every window is the piece's prefix (BOS,
control tokens, cond:end) followed by a stretch of its music, so the model always sees the
conditions it is asked to follow. Targets inside the prefix are ignored: conditions are inputs, not
something to predict.

Augmentation (RandomWindowDataset): ``transpose=k`` shifts every pitched note of a window by one
random interval in [-k, k], limited so no note leaves the tokenizer's pitch range. It works on token
ids through the tokenizer's pitch table, and drums (separate PitchDrum tokens) never move.
``source_weights`` scales how often files are drawn by the id prefix before ":" (e.g. "maestro").
Without augmentation or prefixes the random draws are exactly those of earlier versions, so old
runs stay reproducible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..tokenization.cache import TokenSplit

IGNORE_INDEX = -100


class _CacheBacked(Dataset):
    def __init__(self, cache_dir: str | Path, split: str):
        self.cache_dir, self.split_name = str(cache_dir), split
        self._split: TokenSplit | None = None

    @property
    def split(self) -> TokenSplit:
        if self._split is None:
            self._split = TokenSplit.load(Path(self.cache_dir), self.split_name)
        return self._split

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_split"] = None
        return d


def _make_pair(chunk: np.ndarray, seq_len: int, pad_id: int,
               prefix: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(chunk)
    buf = np.full(seq_len + 1, pad_id, dtype=np.int64)
    buf[:n] = chunk
    x = torch.from_numpy(buf[:-1].copy())
    y = torch.from_numpy(buf[1:].copy())
    if n < seq_len + 1:
        y[max(n - 1, 0):] = IGNORE_INDEX
    if prefix > 1:
        y[: prefix - 1] = IGNORE_INDEX     # targets that are control tokens
    return x, y


def _with_prefix(seq: np.ndarray, prefix: int, start: int, room: int) -> np.ndarray:
    return np.concatenate([seq[:prefix], seq[prefix + start: prefix + start + room]])


class RandomWindowDataset(_CacheBacked):
    def __init__(self, cache_dir, split: str, seq_len: int, samples_per_epoch: int,
                 seed: int, pad_id: int, min_file_tokens: int = 2, transpose: int = 0,
                 pitch_of: list[int] | None = None, pitch_to: dict[int, int] | None = None,
                 source_weights: dict[str, float] | None = None):
        super().__init__(cache_dir, split)
        self.seq_len, self.n, self.seed, self.pad_id = seq_len, samples_per_epoch, seed, pad_id
        self.epoch = 0
        index = self.split.index
        lengths = np.array([e["length"] for e in index], dtype=np.float64)
        self.prefixes = np.array([e.get("prefix", 0) for e in index], dtype=np.int64)
        if (self.prefixes >= seq_len).any():
            raise ValueError("a conditioning prefix is as long as the training window")
        self.files = np.flatnonzero(lengths - self.prefixes >= min_file_tokens)
        if len(self.files) == 0:
            raise ValueError(f"no files with >= {min_file_tokens} tokens in split {split}")
        w = lengths[self.files]
        if source_weights:
            src = [index[f]["id"].split(":", 1)[0] for f in self.files]
            w = w * np.array([source_weights.get(s, 1.0) for s in src])
        self.cdf = np.cumsum(w / w.sum())
        self.transpose = int(transpose)
        if self.transpose:
            if pitch_of is None or pitch_to is None:
                raise ValueError("transpose needs the tokenizer's pitch table")
            self.pitch_of = np.asarray(pitch_of, dtype=np.int64)
            self.pitch_to = np.full(128, -1, dtype=np.int64)
            for p, i in pitch_to.items():
                self.pitch_to[p] = i
            self.pitch_lo, self.pitch_hi = min(pitch_to), max(pitch_to)
        self._split = None  # don't carry the mmap into workers

    def _transpose(self, chunk: np.ndarray, u: float) -> np.ndarray:
        p = self.pitch_of[chunk]
        m = p >= 0
        if not m.any():
            return chunk
        lo = max(-self.transpose, self.pitch_lo - int(p[m].min()))
        hi = min(self.transpose, self.pitch_hi - int(p[m].max()))
        if lo > hi:
            return chunk
        s = lo + min(int(u * (hi - lo + 1)), hi - lo)
        if s:
            chunk = chunk.copy()
            chunk[m] = self.pitch_to[p[m] + s]
        return chunk

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        f = int(self.files[min(np.searchsorted(self.cdf, rng.random()), len(self.files) - 1)])
        seq = self.split.sequence(f)
        L = self.seq_len
        P = int(self.prefixes[f])
        if P:
            room, body = L + 1 - P, len(seq) - P
            start = int(rng.integers(0, body - room + 1)) if body > room else 0
            chunk = _with_prefix(np.asarray(seq), P, start, room)
        elif len(seq) > L + 1:
            start = int(rng.integers(0, len(seq) - L))
            chunk = np.asarray(seq[start: start + L + 1])
        else:
            chunk = np.asarray(seq)
        if self.transpose:
            chunk = self._transpose(chunk.astype(np.int64), float(rng.random()))
        return _make_pair(chunk, L, self.pad_id, P)


class SequentialWindowDataset(_CacheBacked):
    def __init__(self, cache_dir, split: str, seq_len: int, pad_id: int,
                 max_windows: int | None = None, source: str | None = None):
        """source: keep only files whose id starts with "<source>:" (e.g. "lakh")."""
        super().__init__(cache_dir, split)
        self.seq_len, self.pad_id = seq_len, pad_id
        windows = []
        for fi, e in enumerate(self.split.index):
            if source is not None and not e["id"].startswith(source + ":"):
                continue
            P = e.get("prefix", 0)
            if P:
                # the window's first music token is itself a target (predicted from the prefix),
                # so a window scores seq_len + 1 - P music tokens
                stride, end = seq_len + 1 - P, e["length"] - P
            else:   # the original layout: the first token of a window is context only
                stride, end = seq_len, max(e["length"] - 1, 0)
            for start in range(0, end, stride):
                windows.append((fi, start))
        if max_windows is not None and len(windows) > max_windows:
            pick = np.linspace(0, len(windows) - 1, max_windows).round().astype(int)
            windows = [windows[k] for k in pick]
        self.windows = windows
        self._split = None

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        fi, start = self.windows[i]
        seq = self.split.sequence(fi)
        P = self.split.index[fi].get("prefix", 0)
        if P:
            chunk = _with_prefix(np.asarray(seq), P, start, self.seq_len + 1 - P)
        else:
            chunk = np.asarray(seq[start: start + self.seq_len + 1])
        return _make_pair(chunk, self.seq_len, self.pad_id, P)
