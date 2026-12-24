"""Window datasets over a token cache.

Both datasets open the memory-mapped cache lazily, so they pickle cheaply into DataLoader workers
(Windows uses `spawn`, which pickles the dataset).

* RandomWindowDataset  - training. Item i of epoch e is a pure function of (seed, e, i): a file is
  drawn with probability proportional to its length (so every token is roughly equally likely),
  then a random window inside it. Determinism makes mid-epoch resume exact.
* SequentialWindowDataset - evaluation. Fixed, non-overlapping windows; optionally capped by
  taking evenly spaced windows, so the validation set never changes between epochs or runs.

Targets at padding positions are IGNORE_INDEX so they never contribute to the loss.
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


def _make_pair(chunk: np.ndarray, seq_len: int, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(chunk)
    buf = np.full(seq_len + 1, pad_id, dtype=np.int64)
    buf[:n] = chunk
    x = torch.from_numpy(buf[:-1].copy())
    y = torch.from_numpy(buf[1:].copy())
    if n < seq_len + 1:
        y[max(n - 1, 0):] = IGNORE_INDEX
    return x, y


class RandomWindowDataset(_CacheBacked):
    def __init__(self, cache_dir, split: str, seq_len: int, samples_per_epoch: int,
                 seed: int, pad_id: int, min_file_tokens: int = 2):
        super().__init__(cache_dir, split)
        self.seq_len, self.n, self.seed, self.pad_id = seq_len, samples_per_epoch, seed, pad_id
        self.epoch = 0
        lengths = np.array([e["length"] for e in self.split.index], dtype=np.float64)
        self.files = np.flatnonzero(lengths >= min_file_tokens)
        if len(self.files) == 0:
            raise ValueError(f"no files with >= {min_file_tokens} tokens in split {split}")
        w = lengths[self.files]
        self.cdf = np.cumsum(w / w.sum())
        self._split = None  # don't carry the mmap into workers

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        f = int(self.files[min(np.searchsorted(self.cdf, rng.random()), len(self.files) - 1)])
        seq = self.split.sequence(f)
        L = self.seq_len
        if len(seq) > L + 1:
            start = int(rng.integers(0, len(seq) - L))
            chunk = seq[start: start + L + 1]
        else:
            chunk = seq
        return _make_pair(np.asarray(chunk), L, self.pad_id)


class SequentialWindowDataset(_CacheBacked):
    def __init__(self, cache_dir, split: str, seq_len: int, pad_id: int,
                 max_windows: int | None = None):
        super().__init__(cache_dir, split)
        self.seq_len, self.pad_id = seq_len, pad_id
        windows = []
        for fi, e in enumerate(self.split.index):
            n = e["length"]
            for start in range(0, max(n - 1, 0), seq_len):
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
        return _make_pair(np.asarray(seq[start: start + self.seq_len + 1]), self.seq_len, self.pad_id)
