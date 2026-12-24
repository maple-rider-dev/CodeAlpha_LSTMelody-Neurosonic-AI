"""Versioned on-disk token caches.

Layout of one cache (all under data/processed/, gitignored)::

    <dataset>/<cache_id>/
        cache.json            key material + per-split stats (the cache is valid only if this matches)
        tokenizer.json        tokenizer parameters needed to decode
        <split>.tokens.npy    one flat uint16/uint32 array: every file's tokens concatenated
        <split>.index.json    [{"id": file, "offset": int, "length": int[, "prefix": int]}, ...]

``prefix`` (conditioned caches only) is the number of leading tokens that form the piece's
conditioning prefix (BOS, control tokens, cond:end). Training windows always start with it.

`cache_id` is a hash of the tokenizer config, the dataset file-list hash, the split scheme and the
cache format version, so changing any of them creates a new cache instead of silently reusing one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1


def cache_id(tokenizer_config: dict, file_list_sha256: str, split_scheme: str) -> str:
    material = json.dumps(
        {"format": FORMAT_VERSION, "tokenizer": tokenizer_config,
         "files": file_list_sha256, "split_scheme": split_scheme},
        sort_keys=True,
    )
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _dtype_for(vocab_size: int):
    return np.uint16 if vocab_size <= np.iinfo(np.uint16).max + 1 else np.uint32


def write_split(out_dir: Path, split: str, seqs: dict[str, list[int]], vocab_size: int,
                prefix_lens: dict[str, int] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = _dtype_for(vocab_size)
    index, offset = [], 0
    for fid in sorted(seqs):
        n = len(seqs[fid])
        entry = {"id": fid, "offset": offset, "length": n}
        if prefix_lens is not None:
            if not 0 < prefix_lens[fid] < n:
                raise ValueError(f"prefix length {prefix_lens[fid]} invalid for {fid} ({n} tokens)")
            entry["prefix"] = prefix_lens[fid]
        index.append(entry)
        offset += n
    flat = np.empty(offset, dtype=dtype)
    for entry in index:
        s = seqs[entry["id"]]
        if s and (min(s) < 0 or max(s) >= vocab_size):
            raise ValueError(f"token id out of range in {entry['id']}")
        flat[entry["offset"]: entry["offset"] + entry["length"]] = s
    np.save(out_dir / f"{split}.tokens.npy", flat)
    (out_dir / f"{split}.index.json").write_text(json.dumps(index), encoding="utf-8")
    lengths = [e["length"] for e in index]
    return {
        "files": len(index),
        "tokens": int(offset),
        "dtype": np.dtype(dtype).name,
        "min_len": min(lengths, default=0),
        "max_len": max(lengths, default=0),
        "mean_len": round(offset / len(index), 1) if index else 0,
    }


def write_cache_meta(out_dir: Path, meta: dict) -> None:
    (out_dir / "cache.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


@dataclass
class TokenSplit:
    tokens: np.ndarray          # memory-mapped flat array
    index: list[dict]

    @classmethod
    def load(cls, cache_dir: Path, split: str) -> TokenSplit:
        tokens = np.load(cache_dir / f"{split}.tokens.npy", mmap_mode="r")
        index = json.loads((cache_dir / f"{split}.index.json").read_text(encoding="utf-8"))
        return cls(tokens, index)

    def sequence(self, i: int) -> np.ndarray:
        e = self.index[i]
        return self.tokens[e["offset"]: e["offset"] + e["length"]]

    def __len__(self) -> int:
        return len(self.index)

    def ids(self) -> list[str]:
        return [e["id"] for e in self.index]


def load_cache_meta(cache_dir: Path) -> dict:
    return json.loads((cache_dir / "cache.json").read_text(encoding="utf-8"))
