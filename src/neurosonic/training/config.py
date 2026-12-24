"""Experiment configuration (YAML <-> dataclasses). The resolved config is saved with every run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    cache_dir: str = ""                 # data/processed/<dataset>/<cache_id>
    seq_len: int = 512
    train_samples_per_epoch: int = 20000
    val_max_windows: int | None = 2000
    num_workers: int = 4
    pin_memory: bool = True
    augment_transpose: int = 0          # max semitones of random transposition (train only); 0 = off
    source_weights: dict[str, float] = field(default_factory=dict)   # e.g. {"maestro": 4.0}


@dataclass
class ModelConfig:
    type: str = "lstm"
    params: dict[str, Any] = field(default_factory=dict)   # passed to the model's config class


@dataclass
class TrainConfig:
    batch_size: int = 32                # micro-batch; choose from scripts/vram_sweep.py results
    grad_accum_steps: int = 1
    epochs: int = 50
    lr: float = 1e-3
    min_lr_ratio: float = 0.05
    warmup_steps: int = 500
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    grad_clip: float = 1.0
    precision: str = "fp32"             # fp32 | fp16 | bf16 - only use what the smoke test verified
    allow_tf32: bool = False
    # Cap the CUDA caching allocator. On Windows (WDDM) the driver otherwise silently spills
    # into system RAM when VRAM runs out (measured: 27 GB "peak" on a 16 GB card, ~40x slower)
    # instead of raising out-of-memory.
    max_vram_fraction: float = 0.9
    early_stopping_patience: int = 5    # epochs without val improvement; 0 disables
    min_delta: float = 1e-3
    log_every_steps: int = 50
    checkpoint_every_steps: int = 0     # 0 = only at epoch end
    seed: int = 1234
    deterministic: bool = False


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    runs_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, raw: dict | None):
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**raw)


def from_dict(d: dict) -> ExperimentConfig:
    d = dict(d)
    cfg = ExperimentConfig(
        name=d.pop("name", "experiment"),
        runs_dir=d.pop("runs_dir", "runs"),
        data=_build(DataConfig, d.pop("data", None)),
        model=_build(ModelConfig, d.pop("model", None)),
        train=_build(TrainConfig, d.pop("train", None)),
        notes=d.pop("notes", ""),
    )
    if d:
        raise ValueError(f"unknown top-level config keys: {sorted(d)}")
    cfg.train.betas = tuple(cfg.train.betas)
    if cfg.train.precision not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"precision must be fp32|fp16|bf16, got {cfg.train.precision}")
    return cfg


def load_config(path: str | Path) -> ExperimentConfig:
    return from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    d = cfg.to_dict()
    d["train"]["betas"] = list(d["train"]["betas"])
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
