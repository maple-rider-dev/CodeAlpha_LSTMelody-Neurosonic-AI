"""GPU telemetry via NVML (instantaneous samples) and PyTorch allocator stats."""

from __future__ import annotations

import torch

from ..cuda import cuda_usable


class GPUMonitor:
    def __init__(self, index: int = 0):
        self.handle = None
        self.error: str | None = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as e:  # telemetry is optional
            self.error = f"{type(e).__name__}: {e}"

    def sample(self) -> dict:
        out: dict = {}
        if cuda_usable():
            out["torch_alloc_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
            out["torch_reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20, 1)
            out["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if self.handle is not None:
            try:
                u = self._nvml.nvmlDeviceGetUtilizationRates(self.handle)
                m = self._nvml.nvmlDeviceGetMemoryInfo(self.handle)
                out["gpu_util_pct"] = int(u.gpu)
                out["gpu_mem_used_mib"] = round(m.used / 2**20)   # whole device, all processes
                out["gpu_power_w"] = round(self._nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000, 1)
            except Exception as e:
                out["nvml_error"] = str(e)
        return out
