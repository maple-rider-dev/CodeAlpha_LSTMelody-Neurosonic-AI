"""Whether a CUDA device can actually be used.

``torch.cuda.is_available()`` alone is not enough: with ``CUDA_VISIBLE_DEVICES=""`` on a machine
that has a GPU, torch 2.11 reports it available with 0 devices (measured 2026-12-24), and any
device query then fails. Every GPU decision in the package goes through ``cuda_usable()``.
"""

from __future__ import annotations

import torch


def cuda_usable() -> bool:
    return torch.cuda.is_available() and torch.cuda.device_count() > 0
