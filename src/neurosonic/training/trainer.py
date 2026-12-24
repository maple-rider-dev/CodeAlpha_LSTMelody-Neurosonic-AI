"""Training loop.

Features: AMP (fp16 with GradScaler / bf16 / fp32), gradient accumulation, warmup + cosine LR,
gradient clipping, exact resume (model/optimizer/scheduler/scaler/RNG + position inside the epoch),
best-checkpoint selection on validation loss, early stopping, overfitting flags, JSONL metrics,
optional TensorBoard, and a status.json the backend can poll without touching the training process.

Run directory layout::

    runs/<name>_<YYYYmmdd_HHMMSS>/
        config.yaml  env.json  status.json  metrics.jsonl  history.json
        checkpoints/last.pt  checkpoints/best.pt
        tb/ (if tensorboard is installed)
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..cuda import cuda_usable
from ..models.lstm import LSTMLM, LSTMConfig
from ..models.transformer import TransformerConfig, TransformerLM
from ..tokenization.cache import load_cache_meta
from .config import ExperimentConfig, from_dict, save_config
from .dataset import IGNORE_INDEX, RandomWindowDataset, SequentialWindowDataset
from .telemetry import GPUMonitor

MODEL_REGISTRY = {"lstm": (LSTMConfig, LSTMLM), "transformer": (TransformerConfig, TransformerLM)}
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def build_model(model_cfg, vocab_size: int, pad_id: int) -> torch.nn.Module:
    if model_cfg.type not in MODEL_REGISTRY:
        raise ValueError(f"unknown model type {model_cfg.type!r}; have {sorted(MODEL_REGISTRY)}")
    cfg_cls, model_cls = MODEL_REGISTRY[model_cfg.type]
    return model_cls(cfg_cls(vocab_size=vocab_size, pad_id=pad_id, **model_cfg.params))


def logits_of(out):
    return out[0] if isinstance(out, tuple) else out


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def lr_lambda(warmup: int, total: int, min_ratio: float):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return f


def param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay, seen = [], [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 and "emb" not in name else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class Trainer:
    def __init__(self, cfg: ExperimentConfig, resume: str | Path | None = None,
                 device: str = "cuda", max_steps: int | None = None):
        if device == "cuda" and not cuda_usable():
            raise RuntimeError("CUDA requested but not available")
        self.device = torch.device(device)
        self.max_steps = max_steps        # optional hard cap (smoke runs / tests)
        ckpt = None
        if resume:
            ckpt = torch.load(resume, map_location="cpu", weights_only=False)
            cfg = from_dict(ckpt["config"])
            self.run_dir = Path(resume).resolve().parent.parent
        else:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.run_dir = Path(cfg.runs_dir) / f"{cfg.name}_{stamp}"
        self.cfg = cfg
        t, d = cfg.train, cfg.data
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        seed_everything(t.seed, t.deterministic)
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(t.max_vram_fraction)
        torch.backends.cuda.matmul.allow_tf32 = t.allow_tf32
        torch.backends.cudnn.allow_tf32 = t.allow_tf32

        meta = load_cache_meta(Path(d.cache_dir))
        self.vocab_size, self.pad_id = int(meta["vocab_size"]), int(meta["pad_id"])
        pitch_of = pitch_to = None
        if d.augment_transpose:
            from ..tokenization.base import load_tokenizer  # only augmentation needs the tokenizer
            pitch_of, pitch_to = load_tokenizer(Path(d.cache_dir)).pitch_table()
        self.train_ds = RandomWindowDataset(d.cache_dir, "train", d.seq_len,
                                            d.train_samples_per_epoch, t.seed, self.pad_id,
                                            transpose=d.augment_transpose, pitch_of=pitch_of,
                                            pitch_to=pitch_to, source_weights=d.source_weights or None)
        self.val_ds = SequentialWindowDataset(d.cache_dir, "validation", d.seq_len, self.pad_id,
                                              d.val_max_windows)

        self.model = build_model(cfg.model, self.vocab_size, self.pad_id).to(self.device)
        self.opt = torch.optim.AdamW(param_groups(self.model, t.weight_decay), lr=t.lr, betas=t.betas,
                                     fused=self.device.type == "cuda")
        self.micro_per_epoch = (d.train_samples_per_epoch // t.batch_size // t.grad_accum_steps) * t.grad_accum_steps
        if self.micro_per_epoch == 0:
            raise ValueError("train_samples_per_epoch too small for batch_size * grad_accum_steps")
        self.steps_per_epoch = self.micro_per_epoch // t.grad_accum_steps
        total = self.steps_per_epoch * t.epochs
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lr_lambda(t.warmup_steps, total, t.min_lr_ratio))
        self.amp_dtype = _DTYPES[t.precision]
        if self.device.type != "cuda" and t.precision != "fp32":
            raise ValueError("fp16/bf16 autocast is only supported here on CUDA")
        self.scaler = torch.amp.GradScaler("cuda", enabled=t.precision == "fp16")

        self.epoch, self.micro_done, self.global_step = 0, 0, 0
        self.best_val, self.epochs_no_improve = float("inf"), 0
        self.history: list[dict] = []
        if ckpt is not None:
            self._restore(ckpt)
        else:
            save_config(cfg, self.run_dir / "config.yaml")
            from ..hardware import environment_info
            _atomic_json(self.run_dir / "env.json", {
                **environment_info(), "cache_meta": meta,
                "parameters": sum(p.numel() for p in self.model.parameters()),
            })
        self.gpu = GPUMonitor()
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.run_dir / "tb"))
        except Exception:  # tensorboard optional
            pass

    # ------------------------------------------------------------------ checkpointing
    def _state(self) -> dict:
        return {
            "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(), "scaler": self.scaler.state_dict(),
            "epoch": self.epoch, "micro_done": self.micro_done, "global_step": self.global_step,
            "best_val": self.best_val, "epochs_no_improve": self.epochs_no_improve,
            "history": self.history, "config": self.cfg.to_dict(),
            "vocab_size": self.vocab_size, "pad_id": self.pad_id,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if cuda_usable() else None},
        }

    def _restore(self, ck: dict) -> None:
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.micro_done, self.global_step = ck["epoch"], ck["micro_done"], ck["global_step"]
        self.best_val, self.epochs_no_improve = ck["best_val"], ck["epochs_no_improve"]
        self.history = ck["history"]
        r = ck["rng"]
        random.setstate(r["python"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch"])
        if r["cuda"] is not None and cuda_usable():
            torch.cuda.set_rng_state_all(r["cuda"])

    def save(self, name: str) -> Path:
        path = self.run_dir / "checkpoints" / f"{name}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(self._state(), tmp)
        os.replace(tmp, path)
        return path

    # ------------------------------------------------------------------ logging
    def _log(self, rec: dict) -> None:
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if self.tb is not None:
            for k, v in rec.items():
                if isinstance(v, (int, float)) and k not in ("step", "epoch"):
                    self.tb.add_scalar(f"{rec['type']}/{k}", v, rec["step"])

    def _status(self, state: str, **extra) -> None:
        _atomic_json(self.run_dir / "status.json", {
            "state": state, "pid": os.getpid(), "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "name": self.cfg.name, "model": self.cfg.model.type, "epoch": self.epoch,
            "epochs": self.cfg.train.epochs, "global_step": self.global_step,
            "steps_per_epoch": self.steps_per_epoch, "best_val_loss": self.best_val
            if math.isfinite(self.best_val) else None, **extra,
        })

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self) -> dict:
        self.model.eval()
        d = self.cfg.data
        loader = DataLoader(self.val_ds, batch_size=self.cfg.train.batch_size, shuffle=False,
                            num_workers=d.num_workers, pin_memory=d.pin_memory,
                            generator=torch.Generator().manual_seed(0))
        loss_sum, correct, count = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=self.amp_dtype,
                                enabled=self.amp_dtype != torch.float32):
                logits = logits_of(self.model(x))
            logits = logits.float().flatten(0, 1)
            yf = y.flatten()
            loss_sum += F.cross_entropy(logits, yf, ignore_index=IGNORE_INDEX, reduction="sum").item()
            mask = yf != IGNORE_INDEX
            correct += (logits.argmax(-1)[mask] == yf[mask]).sum().item()
            count += mask.sum().item()
        self.model.train()
        loss = loss_sum / max(count, 1)
        return {"val_loss": loss, "val_ppl": math.exp(min(loss, 50)), "val_acc": correct / max(count, 1),
                "val_tokens": count}

    # ------------------------------------------------------------------ training
    def fit(self) -> dict:
        t = self.cfg.train
        self._status("running")
        self.model.train()
        stop_reason = None
        try:
            while self.epoch < t.epochs and stop_reason is None:
                stop_reason = self._train_epoch()
                if stop_reason == "max_steps":
                    break
                ev = self.evaluate()
                rec = self._end_epoch(ev)
                if t.early_stopping_patience and self.epochs_no_improve >= t.early_stopping_patience:
                    stop_reason = "early_stopping"
                print(f"epoch {rec['epoch']}: train {rec['train_loss']:.4f}  val {rec['val_loss']:.4f}  "
                      f"best {self.best_val:.4f}  {rec['epoch_time_s']:.0f}s"
                      + ("  [overfitting suspected]" if rec["overfitting_suspected"] else ""))
        except KeyboardInterrupt:
            # Partially accumulated gradients are discarded; resume redoes those micro-batches.
            self.micro_done -= self.micro_done % t.grad_accum_steps
            self.save("last")
            self._status("interrupted")
            raise
        except Exception as e:
            self._status("failed", error=f"{type(e).__name__}: {e}"[:500])
            raise
        finally:
            if self.tb is not None:
                self.tb.flush()
        final = stop_reason or "completed"
        self._status(final if final != "max_steps" else "stopped_max_steps")
        return {"run_dir": str(self.run_dir), "stop_reason": final,
                "best_val_loss": self.best_val if math.isfinite(self.best_val) else None,  # JSON-safe
                "history": self.history}

    def _train_epoch(self) -> str | None:
        t, d = self.cfg.train, self.cfg.data
        self.train_ds.set_epoch(self.epoch)
        start = self.micro_done * t.batch_size
        sampler = range(start, self.micro_per_epoch * t.batch_size)
        # An explicit generator stops the DataLoader from drawing its base seed from the global
        # torch RNG; otherwise creating a loader on resume would shift the dropout RNG stream.
        loader = DataLoader(self.train_ds, batch_size=t.batch_size, sampler=sampler,
                            num_workers=d.num_workers, pin_memory=d.pin_memory, drop_last=True,
                            generator=torch.Generator().manual_seed(t.seed * 1000 + self.epoch))
        if self.micro_done == 0 or not hasattr(self, "_epoch_t0"):
            # After a mid-epoch resume, epoch train-loss/time cover only the resumed part.
            self._epoch_t0, self._epoch_loss, self._epoch_tok = time.perf_counter(), 0.0, 0
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        win_loss, win_tok, win_samples, win_t0 = 0.0, 0, 0, time.perf_counter()
        bad_steps = 0
        for x, y in loader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=self.amp_dtype,
                                enabled=self.amp_dtype != torch.float32):
                logits = logits_of(self.model(x))
            ntok = int((y != IGNORE_INDEX).sum())
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX)
            self.scaler.scale(loss / t.grad_accum_steps).backward()
            lv = loss.item()
            if math.isfinite(lv):
                win_loss += lv * ntok
                win_tok += ntok
                self._epoch_loss += lv * ntok
                self._epoch_tok += ntok
            win_samples += x.size(0)
            self.micro_done += 1

            if self.micro_done % t.grad_accum_steps:
                continue
            self.scaler.unscale_(self.opt)
            gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            if not torch.isfinite(gnorm):
                bad_steps += 1
                if t.precision != "fp16" and bad_steps >= 10:
                    raise FloatingPointError("10 non-finite gradient steps; aborting")
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            self.sched.step()
            self.global_step += 1

            if self.global_step % t.log_every_steps == 0:
                if cuda:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - win_t0
                rec = {"type": "step", "step": self.global_step, "epoch": self.epoch,
                       "train_loss": win_loss / max(win_tok, 1), "lr": self.sched.get_last_lr()[0],
                       "grad_norm": float(gnorm), "samples_per_s": win_samples / dt,
                       "tokens_per_s": win_tok / dt, "scale": self.scaler.get_scale()
                       if self.scaler.is_enabled() else None, **self.gpu.sample()}
                self._log(rec)
                self._status("running", last=rec)
                win_loss, win_tok, win_samples, win_t0 = 0.0, 0, 0, time.perf_counter()
            if t.checkpoint_every_steps and self.global_step % t.checkpoint_every_steps == 0:
                self.save("last")
            if self.max_steps is not None and self.global_step >= self.max_steps:
                self.save("last")
                return "max_steps"
        return None

    def _end_epoch(self, ev: dict) -> dict:
        t = self.cfg.train
        train_loss = self._epoch_loss / max(self._epoch_tok, 1)
        improved = ev["val_loss"] < self.best_val - t.min_delta
        if improved:
            self.best_val, self.epochs_no_improve = ev["val_loss"], 0
        else:
            self.epochs_no_improve += 1
        rec = {"type": "epoch", "step": self.global_step, "epoch": self.epoch, "train_loss": train_loss,
               **ev, "epoch_time_s": time.perf_counter() - self._epoch_t0,
               "generalization_gap": ev["val_loss"] - train_loss, "improved": improved,
               "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)
               if self.device.type == "cuda" else None}
        prev = self.history[-2:]
        rec["overfitting_suspected"] = bool(
            len(prev) == 2 and ev["val_loss"] > prev[-1]["val_loss"] > prev[-2]["val_loss"]
            and train_loss < prev[-1]["train_loss"])
        self.history.append({k: rec[k] for k in ("epoch", "step", "train_loss", "val_loss", "val_acc",
                                                 "epoch_time_s", "peak_vram_mib", "improved")})
        self._log(rec)
        self.epoch += 1
        self.micro_done = 0
        self.save("last")
        if improved:
            self.save("best")
        _atomic_json(self.run_dir / "history.json", self.history)
        self._status("running", last=rec)
        return rec
