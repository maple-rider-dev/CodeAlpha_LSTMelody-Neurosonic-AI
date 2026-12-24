"""Lakh MIDI Dataset v0.1, Clean MIDI subset: manifest, song grouping and leakage-safe splits.

The archive is extracted by content hash (``files/<sha[:2]>/<sha>.mid``) because many original
names are invalid or too long on Windows; ``extract_manifest.jsonl`` keeps every original
``clean_midi/<artist>/<title>.mid`` path.

Lakh has no official split. Files are grouped so that every version of a song lands in one split:

* the same artist and title, ignoring the ``.1``, ``.2`` ... suffixes that mark alternative
  transcriptions;
* the same title by different artists (covers), conservatively, even though some unrelated songs
  share a title;
* identical note content (``content_hash``), whatever the names.

Each group then goes to train/validation/test by a hash of its key, so assignments stay stable when
files are added. Near-duplicates that names miss are caught afterwards by melody n-gram overlap
(``neardup.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .splits import normalize_key

# ".2" marks an alternative transcription, except after "No"/"Op" ("Mambo No.5", "Op.28").
_VERSION_SUFFIX = re.compile(r"(?<!\bno)(?<!\bop)\.\d+$", re.IGNORECASE)
FRACTIONS = (0.90, 0.05, 0.05)       # train, validation, test


@dataclass(frozen=True)
class LakhEntry:
    sha256: str
    path: str        # relative to the dataset root, e.g. files/ab/ab12....mid
    artist: str
    title: str


def song_title(title: str) -> str:
    """Title without the alternative-version suffix: 'Help Me Rhonda.2' -> 'Help Me Rhonda'."""
    return _VERSION_SUFFIX.sub("", title.strip())


def song_key(artist: str, title: str) -> str:
    return f"{normalize_key(artist)}::{normalize_key(song_title(title))}"


def title_key(title: str) -> str:
    return normalize_key(song_title(title))


def load_manifest(root: str | Path) -> list[LakhEntry]:
    root = Path(root)
    out = []
    with (root / "extract_manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            o = r["originals"][0]
            out.append(LakhEntry(r["sha256"], r["path"], o["artist"], o["title"]))
    return out


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)   # deterministic root


def group_entries(entries: list[LakhEntry], content_hashes: dict[str, str | None]) -> dict[str, str]:
    """path -> group key. The key is the smallest song key in the group, so it is stable."""
    uf = _UnionFind()
    for e in entries:
        s = "song:" + song_key(e.artist, e.title)
        uf.union("file:" + e.path, s)
        t = title_key(e.title)
        if t:
            uf.union(s, "title:" + t)
        h = content_hashes.get(e.path)
        if h:
            uf.union("file:" + e.path, "content:" + h)
    roots: dict[str, list[str]] = {}
    for e in entries:
        roots.setdefault(uf.find("file:" + e.path), []).append(song_key(e.artist, e.title))
    canon = {r: min(keys) for r, keys in roots.items()}
    return {e.path: canon[uf.find("file:" + e.path)] for e in entries}


def hash_split(group: str, fractions: tuple[float, float, float] = FRACTIONS) -> str:
    u = int.from_bytes(hashlib.sha256(group.encode("utf-8")).digest()[:8], "big") / 2**64
    if u < fractions[0]:
        return "train"
    return "validation" if u < fractions[0] + fractions[1] else "test"
