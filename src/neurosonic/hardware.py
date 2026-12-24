"""Hardware capability probes.

Every function here *measures* what works on the current machine instead of assuming it.
Results are plain dicts so they can be written to JSON and compared across runs.
"""

from __future__ import annotations

import math
import platform
import time
import traceback
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .cuda import cuda_usable


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}".strip()[:500]


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        # cudnn.version() also fails when CUDA is built in but no device is visible
        "cudnn": torch.backends.cudnn.version()
        if cuda_usable() and torch.backends.cudnn.is_available() else None,
        "cuda_available": cuda_usable(),
        "arch_list": torch.cuda.get_arch_list() if cuda_usable() else [],
    }
    if cuda_usable():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            device=p.name,
            capability=f"{p.major}.{p.minor}",
            sm_count=p.multi_processor_count,
            vram_total_mib=round(total / 2**20),
            vram_free_mib=round(free / 2**20),
            bf16_supported_flag=torch.cuda.is_bf16_supported(),
        )
    return info


def _time_cuda(fn: Callable[[], Any], warmup: int = 3, iters: int = 10) -> float:
    """Median-free simple mean time in seconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000 / iters


def matmul_probe(dtype: torch.dtype, n: int = 4096, check_n: int = 512) -> dict[str, Any]:
    """Numerical sanity vs float64 plus throughput in TFLOPS."""
    out: dict[str, Any] = {"dtype": str(dtype).replace("torch.", ""), "n": n}
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        a64 = torch.randn(check_n, check_n, device="cuda", dtype=torch.float64, generator=g)
        b64 = torch.randn(check_n, check_n, device="cuda", dtype=torch.float64, generator=g)
        ref = a64 @ b64
        got = (a64.to(dtype) @ b64.to(dtype)).double()
        rel = ((got - ref).norm() / ref.norm()).item()
        out["rel_error_vs_fp64"] = rel
        out["finite"] = bool(torch.isfinite(got).all())

        a = torch.randn(n, n, device="cuda", dtype=dtype)
        b = torch.randn(n, n, device="cuda", dtype=dtype)
        t = _time_cuda(lambda: a @ b)
        out["tflops"] = round(2 * n**3 / t / 1e12, 2)
        out["ok"] = out["finite"] and rel < 0.05
    except Exception as e:  # we want to record any failure
        out.update(ok=False, error=_err(e))
    finally:
        torch.cuda.empty_cache()
    return out


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 512, d: int = 256, layers: int = 2, heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device)
        return self.head(self.enc(self.emb(x), mask=mask, is_causal=True))


def amp_train_step_probe(dtype: torch.dtype | None, steps: int = 20, warmup: int = 3) -> dict[str, Any]:
    """Run real forward/backward/optimizer steps under autocast; check loss/grad stay finite
    and that the loss decreases on a fixed batch (i.e. learning actually happens)."""
    name = "fp32" if dtype is None else str(dtype).replace("torch.", "")
    out: dict[str, Any] = {"autocast": name}
    try:
        torch.manual_seed(0)
        model = _TinyLM().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype is torch.float16)
        x = torch.randint(0, 512, (8, 128), device="cuda")
        y = torch.roll(x, -1, dims=1)
        losses = []
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for i in range(warmup + steps):
            if i == warmup:                 # exclude one-time CUDA/cuDNN init from step timing
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        torch.cuda.synchronize()
        out.update(
            first_loss=round(losses[0], 4),
            last_loss=round(losses[-1], 4),
            loss_decreased=losses[-1] < losses[0],
            finite=all(math.isfinite(v) for v in losses)
            and bool(torch.isfinite(gn)),
            step_ms=round((time.perf_counter() - t0) / steps * 1000, 2),
            peak_mem_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        )
        out["ok"] = out["finite"] and out["loss_decreased"]
    except Exception as e:
        out.update(ok=False, error=_err(e))
    finally:
        torch.cuda.empty_cache()
    return out


def sdpa_probe(dtype: torch.dtype = torch.float16, seq: int = 1024) -> dict[str, Any]:
    """Try each scaled-dot-product-attention backend explicitly, check it matches the math kernel."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    results: dict[str, Any] = {"dtype": str(dtype).replace("torch.", ""), "seq": seq}
    # Tolerance scales with the format's precision: bf16 keeps 8 mantissa bits vs fp16's 11, so a
    # max error of ~2^-6 on O(1) outputs is a correct bf16 result, not a kernel failure.
    tol = {torch.float16: 1e-2, torch.bfloat16: 4e-2}.get(dtype, 1e-4)
    q, k, v = (torch.randn(4, 8, seq, 64, device="cuda", dtype=dtype) for _ in range(3))
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    backends = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
        "math": SDPBackend.MATH,
    }
    for name, be in backends.items():
        try:
            with sdpa_kernel(be):
                outp = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                t = _time_cuda(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
            err = (outp.float() - ref.float()).abs().max().item()
            results[name] = {"ok": err < tol, "max_abs_err": round(err, 5), "tolerance": tol,
                             "ms": round(t * 1000, 3)}
        except Exception as e:
            results[name] = {"ok": False, "error": _err(e)}
    torch.cuda.empty_cache()
    return results


def compile_probe() -> dict[str, Any]:
    """torch.compile needs Triton; on native Windows it is often unavailable. Record, don't assume."""
    out: dict[str, Any] = {}
    try:
        import triton

        out["triton"] = getattr(triton, "__version__", "unknown")
    except Exception as e:
        out["triton"] = None
        out["triton_error"] = _err(e)
    try:
        fn = torch.compile(lambda t: torch.nn.functional.gelu(t) * 2 + 1)
        x = torch.randn(1024, 1024, device="cuda")
        ok = torch.allclose(fn(x), F.gelu(x) * 2 + 1, atol=1e-5)
        out["ok"] = bool(ok)
    except Exception as e:
        out.update(ok=False, error=_err(e), trace_tail=traceback.format_exc()[-400:])
    return out


def transfer_probe(mib: int = 256) -> dict[str, Any]:
    """Host->device bandwidth, pageable vs pinned (decides whether pin_memory helps)."""
    out: dict[str, Any] = {"size_mib": mib}
    n = mib * 2**20 // 4
    for name, pin in (("pageable", False), ("pinned", True)):
        try:
            h = torch.empty(n, dtype=torch.float32, pin_memory=pin)
            d = torch.empty(n, dtype=torch.float32, device="cuda")
            t = _time_cuda(lambda d=d, h=h, pin=pin: d.copy_(h, non_blocking=pin), warmup=2, iters=5)
            out[f"{name}_gbps"] = round(mib / 1024 / t, 2)
        except Exception as e:
            out[f"{name}_error"] = _err(e)
    torch.cuda.empty_cache()
    return out


def run_all() -> dict[str, Any]:
    report: dict[str, Any] = {"environment": environment_info()}
    if not cuda_usable():
        report["error"] = "CUDA not available; GPU probes skipped"
        return report
    torch.backends.cuda.matmul.allow_tf32 = False
    report["matmul"] = [matmul_probe(d) for d in (torch.float32, torch.float16, torch.bfloat16)]
    torch.backends.cuda.matmul.allow_tf32 = True
    tf32 = matmul_probe(torch.float32)
    tf32["dtype"] = "float32+tf32"
    report["matmul"].append(tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    report["amp_train_step"] = [amp_train_step_probe(d) for d in (None, torch.float16, torch.bfloat16)]
    report["sdpa"] = [sdpa_probe(torch.float16), sdpa_probe(torch.bfloat16)]
    report["transfer"] = transfer_probe()
    report["compile"] = compile_probe()
    return report
