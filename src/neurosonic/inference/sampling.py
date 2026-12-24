"""Autoregressive token sampling.

Stateful models (forward returns ``(logits, state)``, e.g. the LSTM) are run incrementally: the
prompt is consumed once, then one token per step with the carried state. Stateless models (forward
returns logits) are re-run on the last ``context_limit`` tokens each step; a KV cache for the
Transformer is a later optimization.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingConfig:
    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_k: int = 0                    # 0 disables
    top_p: float = 1.0                # 1.0 disables
    num_samples: int = 1
    seed: int | None = None
    eos_id: int | None = None
    forbid_ids: list[int] = field(default_factory=list)   # e.g. PAD/BOS, never sampled
    context_limit: int | None = None  # for stateless models

    def validate(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0 or self.num_samples < 1:
            raise ValueError("top_k must be >= 0 and num_samples >= 1")


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """logits: (B, V). Returns a copy with filtered entries set to -inf."""
    logits = logits.clone()
    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits[logits < kth] = float("-inf")
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum - torch.softmax(sorted_logits, dim=-1) >= top_p   # keep the token crossing p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return logits


@torch.no_grad()
def generate(model: torch.nn.Module, prompt: list[int], cfg: SamplingConfig,
             device: str | torch.device = "cuda") -> list[list[int]]:
    """Return `num_samples` lists of newly generated token ids (prompt excluded, EOS included)."""
    cfg.validate()
    if not prompt:
        raise ValueError("prompt must contain at least one token (e.g. BOS)")
    device = torch.device(device)
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device)
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)
    else:
        gen.seed()

    B = cfg.num_samples
    ctx = torch.tensor(prompt, dtype=torch.long, device=device).unsqueeze(0).repeat(B, 1)
    out = model(ctx if cfg.context_limit is None else ctx[:, -cfg.context_limit:])
    stateful = isinstance(out, tuple)
    logits, state = (out[0], out[1]) if stateful else (out, None)
    logits = logits[:, -1].float()

    new = torch.empty(B, 0, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(cfg.max_new_tokens):
        if cfg.forbid_ids:
            logits[:, cfg.forbid_ids] = float("-inf")
        probs = torch.softmax(filter_logits(logits / cfg.temperature, cfg.top_k, cfg.top_p), dim=-1)
        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        if cfg.eos_id is not None:
            nxt = torch.where(finished, torch.full_like(nxt, cfg.eos_id), nxt)
            finished |= nxt == cfg.eos_id
        new = torch.cat([new, nxt[:, None]], dim=1)
        if cfg.eos_id is not None and bool(finished.all()):
            break
        if stateful:
            logits, state = model(nxt[:, None], state)
        else:
            full = torch.cat([ctx, new], dim=1)
            if cfg.context_limit is not None:
                full = full[:, -cfg.context_limit:]
            logits = model(full)
        logits = logits[:, -1].float()

    if was_training:
        model.train()
    results = []
    for row in new.tolist():
        if cfg.eos_id is not None and cfg.eos_id in row:
            row = row[: row.index(cfg.eos_id) + 1]
        results.append(row)
    return results
