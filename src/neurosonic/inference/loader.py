"""Discover training runs and load checkpoints for inference.

Checkpoints are loaded with ``weights_only=False`` because they contain optimizer/RNG state written
by our own trainer. Only load checkpoints from runs you produced; never point this at downloaded
files. Run ids are validated so API callers cannot escape the runs directory.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from ..cuda import cuda_usable
from ..envfile import resolve
from ..tokenization import conditioning
from ..tokenization.base import MusicTokenizer, load_tokenizer
from ..training.config import ExperimentConfig, from_dict
from ..training.trainer import build_model

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
CHECKPOINTS = ("best", "last")


class RunNotFound(LookupError):
    pass


def run_path(runs_dir: Path, run_id: str) -> Path:
    if not RUN_ID_RE.match(run_id or ""):
        raise RunNotFound(f"invalid run id {run_id!r}")
    p = (runs_dir / run_id).resolve()
    if p.parent != runs_dir.resolve() or not (p / "config.yaml").is_file():
        raise RunNotFound(f"run {run_id!r} not found")
    return p


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def describe_run(path: Path) -> dict:
    status = _read_json(path / "status.json", {}) or {}
    history = _read_json(path / "history.json", []) or []
    env = _read_json(path / "env.json", {}) or {}
    ckpts = {c: (path / "checkpoints" / f"{c}.pt").is_file() for c in CHECKPOINTS}
    return {
        "run_id": path.name,
        "state": status.get("state", "unknown"),
        "model": status.get("model"),
        "updated": status.get("updated"),
        "epoch": status.get("epoch"),
        "epochs": status.get("epochs"),
        "global_step": status.get("global_step"),
        "best_val_loss": status.get("best_val_loss"),
        "parameters": env.get("parameters"),
        "epochs_completed": len(history),
        "checkpoints": ckpts,
    }


def list_runs(runs_dir: Path) -> list[dict]:
    if not runs_dir.is_dir():
        return []
    runs = [describe_run(p) for p in runs_dir.iterdir() if p.is_dir() and (p / "config.yaml").is_file()]
    return sorted(runs, key=lambda r: r["updated"] or "", reverse=True)


@dataclass
class LoadedModel:
    run_id: str
    checkpoint: str
    model: torch.nn.Module
    cfg: ExperimentConfig
    tokenizer: MusicTokenizer
    device: torch.device
    step: int
    epoch: int
    best_val_loss: float | None
    parameters: int

    def info(self) -> dict:
        return {"run_id": self.run_id, "checkpoint": self.checkpoint, "model_type": self.cfg.model.type,
                "model_params": self.cfg.model.params, "parameters": self.parameters,
                "step": self.step, "epoch": self.epoch, "best_val_loss": self.best_val_loss,
                "vocab_size": self.tokenizer.vocab_size, "seq_len": self.cfg.data.seq_len,
                "device": str(self.device), "tokenizer": self.tokenizer.config(),
                "controls": conditioning.options(self.tokenizer)}


def load_model(runs_dir: Path, run_id: str, checkpoint: str = "best", device: str = "cuda",
               tokenizer_loader: Callable[[str], MusicTokenizer] = load_tokenizer) -> LoadedModel:
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"checkpoint must be one of {CHECKPOINTS}")
    path = run_path(runs_dir, run_id) / "checkpoints" / f"{checkpoint}.pt"
    if not path.is_file():
        raise RunNotFound(f"run {run_id!r} has no {checkpoint} checkpoint")
    dev = torch.device(device if device != "cuda" or cuda_usable() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = from_dict(ck["config"])
    model = build_model(cfg.model, int(ck["vocab_size"]), int(ck["pad_id"]))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    tok = tokenizer_loader(str(resolve(cfg.data.cache_dir)))   # cache path is repo-relative
    if tok.vocab_size != int(ck["vocab_size"]):
        raise ValueError(f"tokenizer vocab {tok.vocab_size} != checkpoint vocab {ck['vocab_size']}")
    best = ck.get("best_val")
    return LoadedModel(run_id, checkpoint, model, cfg, tok, dev, int(ck["global_step"]), int(ck["epoch"]),
                       best if best is not None and best != float("inf") else None,
                       sum(p.numel() for p in model.parameters()))
