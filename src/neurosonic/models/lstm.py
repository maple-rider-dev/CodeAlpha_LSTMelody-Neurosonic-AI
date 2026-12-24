"""Stage 1 baseline: token-level LSTM language model.

Layers are separate single-layer nn.LSTM modules with nn.Dropout between them, which is
mathematically what nn.LSTM(num_layers=n, dropout=p) does. Reason: on torch 2.11 + cuDNN 9.19
(Windows), nn.LSTM's built-in inter-layer dropout in training mode makes the process crash at
interpreter exit (0xC0000409), after all work has finished. Reproduced in isolation 2026-12-24
(dropout=0.0 or eval mode exit cleanly). Explicit dropout also keeps all randomness on the torch
RNG, which the trainer checkpoints for exact resume.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

State = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class LSTMConfig:
    vocab_size: int
    emb_dim: int = 512
    hidden_dim: int = 1024
    num_layers: int = 3
    dropout: float = 0.2
    tie_weights: bool = True
    pad_id: int = 0


class LSTMLM(nn.Module):
    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=cfg.pad_id)
        self.layers = nn.ModuleList(
            nn.LSTM(cfg.emb_dim if i == 0 else cfg.hidden_dim, cfg.hidden_dim, 1, batch_first=True)
            for i in range(cfg.num_layers)
        )
        self.drop = nn.Dropout(cfg.dropout)
        out_dim = cfg.emb_dim if cfg.tie_weights else cfg.hidden_dim
        self.proj = (nn.Linear(cfg.hidden_dim, cfg.emb_dim)
                     if cfg.tie_weights and cfg.hidden_dim != cfg.emb_dim else None)
        self.head = nn.Linear(out_dim, cfg.vocab_size)
        if cfg.tie_weights:
            self.head.weight = self.emb.weight

    def forward(self, x: torch.Tensor, state: State | None = None) -> tuple[torch.Tensor, State]:
        h = self.drop(self.emb(x))
        new_state: State = []
        for i, layer in enumerate(self.layers):
            h, s = layer(h, None if state is None else state[i])
            new_state.append(s)
            h = self.drop(h)          # between layers and before the head, as in nn.LSTM + output dropout
        if self.proj is not None:
            h = self.proj(h)
        return self.head(h), new_state

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
