from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _path(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else ROOT / p


@dataclass
class Settings:
    runs_dir: Path = field(default_factory=lambda: _path("NEUROSONIC_RUNS_DIR", "runs"))
    outputs_dir: Path = field(default_factory=lambda: _path("NEUROSONIC_OUTPUTS_DIR", "outputs"))
    device: str = field(default_factory=lambda: os.environ.get("NEUROSONIC_DEVICE", "cuda"))
    max_upload_bytes: int = 5 * 2**20
    max_new_tokens_limit: int = 8192
    max_samples_limit: int = 8
    cors_origins: list[str] = field(default_factory=lambda: os.environ.get(
        "NEUROSONIC_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","))

    @property
    def generations_dir(self) -> Path:
        return self.outputs_dir / "generations"

    @property
    def uploads_dir(self) -> Path:
        return self.outputs_dir / "uploads"
