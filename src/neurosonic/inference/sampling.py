"""Autoregressive token sampling.

Stateful models (forward returns ``(logits, state)``, e.g. the LSTM) are run incrementally: the
prompt is consumed once, then one token per step with the carried state. Models with a
``new_cache(window)`` method (the Transformer) are run the same way, with a KV cache whose window
is ``context_limit``. Any other model (forward returns logits) is re-run on the last
``context_limit`` tokens at every step, which is slow; ``use_cache=False`` forces that path for
Transformers too, as a reference.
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
    context_limit: int | None = None  # for stateless / KV-cached models
    use_cache: bool = True            # use the model's KV cache if it has one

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
def generate(model: torch.nn.Module, prompt: list[int] | list[list[int]], cfg: SamplingConfig,
             device: str | torch.device = "cuda") -> list[list[int]]:
    """Return lists of newly generated token ids (prompt excluded, EOS included).

    `prompt` is one prompt (sampled `num_samples` times) or a list of equal-length prompts
    (one continuation each, generated as a single batch; `num_samples` must then be 1)."""
    cfg.validate()
    batched = bool(prompt) and isinstance(prompt[0], list)
    prompts: list[list[int]] = prompt if batched else [prompt]  # type: ignore[assignment]
    if not prompts or not prompts[0]:
        raise ValueError("prompt must contain at least one token (e.g. BOS)")
    if batched:
        if cfg.num_samples != 1:
            raise ValueError("num_samples must be 1 when passing several prompts")
        if len({len(p) for p in prompts}) != 1:
            raise ValueError("batched prompts must all have the same length")
    device = torch.device(device)
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device)
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)
    else:
        gen.seed()

    if batched:
        ctx = torch.tensor(prompts, dtype=torch.long, device=device)
    else:
        ctx = torch.tensor(prompts[0], dtype=torch.long, device=device).unsqueeze(0).repeat(cfg.num_samples, 1)
    B = ctx.size(0)
    first = ctx if cfg.context_limit is None else ctx[:, -cfg.context_limit:]
    if cfg.use_cache and hasattr(model, "new_cache"):
        out = model(first, model.new_cache(cfg.context_limit))
    else:
        out = model(first)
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
