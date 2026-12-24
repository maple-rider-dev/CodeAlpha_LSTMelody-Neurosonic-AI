"""MAESTRO v3.0.0 metadata loading and split construction (MIDI only; audio is not used)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .splits import SPLITS, SplitItem, composition_key, strict_split

REQUIRED_COLUMNS = {
    "canonical_composer", "canonical_title", "split", "year", "midi_filename", "duration",
}


@dataclass(frozen=True)
class MaestroEntry:
    midi: str            # path relative to dataset root, POSIX separators
    composer: str
    title: str
    split: str
    year: int
    duration_s: float

    @property
    def group(self) -> str:
        return composition_key(self.composer, self.title)


class MaestroError(RuntimeError):
    pass


def find_metadata_csv(root: Path) -> Path:
    candidates = sorted(root.glob("maestro-v*.csv"))
    if len(candidates) != 1:
        raise MaestroError(f"expected exactly one maestro-v*.csv in {root}, found {candidates}")
    return candidates[0]


def load_metadata(root: str | Path) -> list[MaestroEntry]:
    root = Path(root)
    path = find_metadata_csv(root)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise MaestroError(f"{path.name} is missing columns: {sorted(missing)}")
        entries = [
            MaestroEntry(
                midi=row["midi_filename"].replace("\\", "/"),
                composer=row["canonical_composer"],
                title=row["canonical_title"],
                split=row["split"],
                year=int(row["year"]),
                duration_s=float(row["duration"]),
            )
            for row in reader
        ]
    bad = {e.split for e in entries} - set(SPLITS)
    if bad:
        raise MaestroError(f"unexpected split names: {bad}")
    if len({e.midi for e in entries}) != len(entries):
        raise MaestroError("duplicate midi_filename rows in metadata")
    return entries


def reconcile_files(root: str | Path, entries: list[MaestroEntry]) -> dict[str, list[str]]:
    """Compare the metadata against files on disk. Returns missing and unlisted files."""
    root = Path(root)
    listed = {e.midi for e in entries}
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.suffix.lower() in {".mid", ".midi"}
    }
    return {"missing": sorted(listed - on_disk), "unlisted": sorted(on_disk - listed)}


def build_splits(entries: list[MaestroEntry]) -> dict:
    """Return {'official': {id: split}, 'strict': {id: split}, 'strict_dropped': {...}, ...}."""
    official = {e.midi: e.split for e in entries}
    result = strict_split([SplitItem(e.midi, e.group, e.split) for e in entries])
    return {
        "official": official,
        "strict": result.assignment,
        "strict_dropped": result.dropped,
        "conflicting_groups": result.conflicting_groups,
    }
