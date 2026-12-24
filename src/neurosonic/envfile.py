"""Minimal .env support (no extra dependency) and repo-relative path resolution."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: str | Path | None = None, override: bool = False) -> None:
    """Load KEY=VALUE lines into os.environ. Empty values are skipped; existing vars win."""
    p = Path(path) if path else REPO_ROOT / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (s.strip() for s in line.split("=", 1))
        if value and (override or key not in os.environ):
            os.environ[key] = value


def resolve(path: str | None) -> Path | None:
    """Resolve a configured path; relative paths are relative to the repository root."""
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
