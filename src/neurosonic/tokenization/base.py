"""Tokenizer interface used by training, inference and the API.

Concrete tokenizers (REMI via miditok, see remi.py) are registered by the `type` stored in a token
cache's cache.json, so a checkpoint always decodes with the tokenizer it was trained on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class MusicTokenizer(Protocol):
    vocab_size: int
    pad_id: int
    bos_id: int | None
    eos_id: int | None

    def encode_file(self, path: str | Path) -> list[int]: ...
    def decode_to_file(self, tokens: list[int], path: str | Path) -> None: ...
    def config(self) -> dict: ...


_LOADERS: dict[str, Callable[[Path], MusicTokenizer]] = {}


def register(kind: str):
    def deco(fn):
        _LOADERS[kind] = fn
        return fn
    return deco


def load_tokenizer(cache_dir: str | Path) -> MusicTokenizer:
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "cache.json").read_text(encoding="utf-8"))
    kind = meta.get("tokenizer_type", "remi")
    if kind not in _LOADERS:
        # import side-effect registers built-in tokenizers
        from . import miditok_tok  # noqa: F401
    if kind not in _LOADERS:
        raise ValueError(f"unknown tokenizer type {kind!r}")
    return _LOADERS[kind](cache_dir)
