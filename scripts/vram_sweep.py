"""Measure peak VRAM and throughput for a model over batch size x sequence length x precision.

Uses random tokens (memory/speed do not depend on token values), real forward + backward + AdamW
steps, and records OOMs instead of crashing. Pick training batch sizes from this table.

  .venv\\Scripts\\python.exe scripts\\vram_sweep.py --config configs\\lstm_baseline.yaml \\
      --batch 16 32 64 128 --seq 256 512 1024 --precision fp32 bf16 fp16
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from neurosonic.tokenization.cache import load_cache_meta  # noqa: E402
from neurosonic.training.config import load_config  # noqa: E402
from neurosonic.training.trainer import _DTYPES, build_model, logits_of  # noqa: E402


def measure(cfg, vocab, pad, batch, seq, precision, steps=5, warmup=2) -> dict:
    rec = {"batch": batch, "seq": seq, "precision": precision}
    model = opt = None
    try:
        torch.manual_seed(0)
        model = build_model(cfg.model, vocab, pad).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        dtype = _DTYPES[precision]
        x = torch.randint(1, vocab, (batch, seq), device="cuda")
        y = torch.randint(1, vocab, (batch, seq), device="cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        losses = []
        for i in range(warmup + steps):
            if i == warmup:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype, enabled=precision != "fp32"):
                logits = logits_of(model(x))
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / steps
        rec.update(ok=all(l == l for l in losses), peak_alloc_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                   peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                   step_ms=round(dt * 1000, 1), tokens_per_s=round(batch * seq / dt),
                   samples_per_s=round(batch / dt, 1))
    except torch.cuda.OutOfMemoryError:
        rec.update(ok=False, oom=True)
    except Exception as e:  # noqa: BLE001 - e.g. a precision unsupported by a kernel
        rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300])
    finally:
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--seq", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--precision", nargs="+", default=["fp32", "bf16", "fp16"])
    ap.add_argument("--vocab", type=int, default=None, help="override if no cache exists yet")
    ap.add_argument("--max-vram-fraction", type=float, default=0.9)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.vocab:
        vocab, pad = args.vocab, 0
    else:
        meta = load_cache_meta(Path(cfg.data.cache_dir))
        vocab, pad = int(meta["vocab_size"]), int(meta["pad_id"])
    free, total = torch.cuda.mem_get_info()
    # Without a cap, WDDM silently spills to system RAM instead of raising OOM.
    torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction)
    print(f"GPU free/total at start: {free / 2**20:.0f}/{total / 2**20:.0f} MiB  vocab={vocab}  "
          f"allocator cap {args.max_vram_fraction:.0%}")
    results = []
    for p in args.precision:
        for s in args.seq:
            for b in sorted(args.batch):
                r = measure(cfg, vocab, pad, b, s, p)
                if r.get("peak_reserved_mib", 0) > total / 2**20:
                    r["spilled_to_system_ram"] = True   # result is not a valid VRAM measurement
                    r["ok"] = False
                results.append(r)
                status = "OOM" if r.get("oom") else ("ok" if r.get("ok") else r.get("error", "fail"))
                print(f"{p:5s} seq={s:5d} batch={b:4d}  {status:6.6s} "
                      f"peak={r.get('peak_alloc_mib', '-'):>6} MiB  step={r.get('step_ms', '-'):>7} ms  "
                      f"tok/s={r.get('tokens_per_s', '-')}")
                if r.get("oom"):
                    break  # larger batches at this seq length will also OOM
    out = ROOT / "runs" / "benchmarks" / f"vram_sweep_{cfg.model.type}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": cfg.to_dict(), "vocab": vocab,
                               "gpu_free_mib_at_start": round(free / 2**20), "results": results}, indent=2),
                   encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
