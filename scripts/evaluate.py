"""Evaluate trained checkpoints with identical prompts, seeds and metrics (M3).

For each held-out file a prompt is cut at a bar boundary about a third of the way in; the model
continues it and the *real* continuation of the same length is the reference. Everything is
reported for both, so each number has a "real music" baseline next to it:

  * token-level loss / perplexity / accuracy on the whole split
  * validity and grammar-error rate of the continuations
  * musical features (means), distribution overlap with the reference continuations
  * repetition, between-sample diversity
  * copy detection vs TRAIN melodies (12-note interval n-grams), for generated AND reference

  .venv\\Scripts\\python.exe scripts\\evaluate.py --run runs\\<run_a> [--run runs\\<run_b>] \\
      [--split validation] [--num-prompts 48] [--prompt-tokens 256] [--new-tokens 1024]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neurosonic.cuda import cuda_usable
from neurosonic.envfile import resolve
from neurosonic.eval import metrics
from neurosonic.inference.loader import load_model
from neurosonic.inference.sampling import SamplingConfig, generate
from neurosonic.midi_io import notes_from_score
from neurosonic.tokenization.cache import TokenSplit
from neurosonic.training.dataset import IGNORE_INDEX, SequentialWindowDataset
from neurosonic.training.trainer import logits_of


def continuation_notes(tok, prompt: list[int], cont: list[int]) -> np.ndarray:
    """Notes of decode(prompt + cont) that are not in decode(prompt). REMI decoding is
    prefix-consistent, so this isolates the continuation (multiset difference)."""
    full = notes_from_score(tok.decode_score(prompt + cont))
    pre = Counter((round(n[0], 4), int(n[2])) for n in notes_from_score(tok.decode_score(prompt)))
    keep = []
    for n in full:
        k = (round(n[0], 4), int(n[2]))
        if pre[k]:
            pre[k] -= 1
        else:
            keep.append(n)
    return np.asarray(keep, dtype=np.float64).reshape(-1, 4)


def pick_prompts(split: TokenSplit, bar_id: int, n: int, prompt_len: int, cont_len: int):
    """Deterministic: n files evenly spaced over the (id-sorted) split; cut at a Bar token near
    one third of each file. Files too short for prompt + continuation are skipped."""
    picks = []
    idx = np.linspace(0, len(split) - 1, min(n * 2, len(split))).round().astype(int)
    for i in dict.fromkeys(idx.tolist()):
        seq = np.asarray(split.sequence(i))
        if len(seq) < prompt_len + cont_len + 2:
            continue
        lo = len(seq) // 3
        bars = np.flatnonzero(seq[lo: len(seq) - prompt_len - cont_len] == bar_id)
        start = lo + int(bars[0]) if len(bars) else lo
        picks.append({"file": split.index[i]["id"], "start": start,
                      "prompt": seq[start: start + prompt_len].tolist(),
                      "reference": seq[start + prompt_len: start + prompt_len + cont_len].tolist()})
        if len(picks) == n:
            break
    return picks


@torch.no_grad()
def split_loss(model, cache_dir, split, seq_len, pad_id, device, batch=64, max_windows=None) -> dict:
    ds = SequentialWindowDataset(cache_dir, split, seq_len, pad_id, max_windows)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(0))
    loss_sum, correct, count = 0.0, 0, 0
    model.eval()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = logits_of(model(x))
        logits, yf = logits.float().flatten(0, 1), y.flatten()
        loss_sum += F.cross_entropy(logits, yf, ignore_index=IGNORE_INDEX, reduction="sum").item()
        m = yf != IGNORE_INDEX
        correct += (logits.argmax(-1)[m] == yf[m]).sum().item()
        count += m.sum().item()
    loss = loss_sum / max(count, 1)
    return {"loss": round(loss, 5), "perplexity": round(math.exp(loss), 3),
            "accuracy": round(correct / max(count, 1), 5), "tokens": count, "windows": len(ds)}


def mean_features(note_sets) -> dict:
    feats = [metrics.features(n) for n in note_sets if len(n)]
    keys = [k for k in (feats[0] if feats else {}) if k != "n_notes"] + ["n_notes"]
    return {k: round(statistics.fmean(f[k] for f in feats), 4) for k in keys} if feats else {}


def build_train_index(cache_dir: Path, tok, n: int) -> metrics.NgramIndex:
    """Interval n-gram index over all TRAIN pieces, from the same tokens the model saw."""
    split = TokenSplit.load(cache_dir, "train")
    idx = metrics.NgramIndex(n=n)
    batch = []
    for i in range(len(split)):
        batch.append(notes_from_score(tok.decode_score(split.sequence(i).tolist())))
        if len(batch) == 64:
            idx.add(batch)
            batch = []
    idx.add(batch)
    return idx


def copy_stats(idx: metrics.NgramIndex, note_sets) -> dict:
    rs = [idx.copied_fraction(n) for n in note_sets if len(n)]
    if not rs:
        return {}
    return {"copied_fraction_mean": round(statistics.fmean(r["copied_fraction"] for r in rs), 4),
            "copied_fraction_max": round(max(r["copied_fraction"] for r in rs), 4),
            "longest_copied_run_notes_max": max(r["longest_copied_run_notes"] for r in rs),
            "longest_copied_run_notes_median": statistics.median(r["longest_copied_run_notes"] for r in rs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="run directory (repeatable)")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--num-prompts", type=int, default=48)
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ngram", type=int, default=12)
    ap.add_argument("--save-samples", type=int, default=6)
    args = ap.parse_args()
    if args.split == "test":
        print("NOTE: evaluating on the TEST split. Use it for final reporting only, not model selection.")

    device = torch.device("cuda" if cuda_usable() else "cpu")
    report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(args), "runs": {}}
    shared = None   # prompts/reference/index are shared across runs with the same cache

    for run_arg in args.run:
        run_dir = Path(run_arg).resolve()
        t0 = time.perf_counter()
        lm = load_model(run_dir.parent, run_dir.name, args.checkpoint, str(device))
        tok, cache_dir = lm.tokenizer, resolve(lm.cfg.data.cache_dir)
        if shared is None or shared["cache"] != cache_dir:
            split = TokenSplit.load(cache_dir, args.split)
            picks = pick_prompts(split, tok.tok["Bar_None"], args.num_prompts, args.prompt_tokens, args.new_tokens)
            ref_notes = [continuation_notes(tok, p["prompt"], p["reference"]) for p in picks]
            print(f"building train {args.ngram}-gram index …", flush=True)
            index = build_train_index(cache_dir, tok, args.ngram)
            shared = {"cache": cache_dir, "picks": picks, "ref_notes": ref_notes, "index": index}
            reference_block = {
                "token_error_rate": round(statistics.fmean(tok.token_errors(p["reference"]) for p in picks), 5),
                "validity_rate": round(statistics.fmean(metrics.validity(n)["valid"] for n in ref_notes), 4),
                "features_mean": mean_features(ref_notes),
                "diversity": metrics.diversity(ref_notes),
                "copy_vs_train": copy_stats(index, ref_notes),
            }
            report["reference"] = {"cache": str(cache_dir), "prompts": len(picks),
                                   "files": [p["file"] for p in picks], "train_ngrams": len(index),
                                   **reference_block}
        picks, ref_notes, index = shared["picks"], shared["ref_notes"], shared["index"]

        loss = split_loss(lm.model, cache_dir, args.split, lm.cfg.data.seq_len, tok.pad_id, device)
        cfg = SamplingConfig(max_new_tokens=args.new_tokens, temperature=args.temperature,
                             top_p=args.top_p, seed=args.seed, eos_id=tok.eos_id,
                             forbid_ids=[tok.pad_id, tok.bos_id],
                             context_limit=None if lm.cfg.model.type == "lstm" else lm.cfg.data.seq_len)
        tg = time.perf_counter()
        conts = generate(lm.model, [p["prompt"] for p in picks], cfg, device)
        gen_s = time.perf_counter() - tg
        gen_notes = [continuation_notes(tok, p["prompt"], c) for p, c in zip(picks, conts, strict=True)]

        block = {
            "checkpoint": lm.info() | {"tokenizer": None},
            f"{args.split}_loss": loss,
            "generation": {"seconds": round(gen_s, 1), "tokens": sum(map(len, conts)),
                           "tokens_per_s": round(sum(map(len, conts)) / gen_s, 1),
                           "ended_with_eos": sum(bool(c and c[-1] == tok.eos_id) for c in conts)},
            "token_error_rate": round(statistics.fmean(tok.token_errors(c) for c in conts), 5),
            "validity_rate": round(statistics.fmean(metrics.validity(n)["valid"] for n in gen_notes), 4),
            "empty_continuations": sum(1 for n in gen_notes if not len(n)),
            "features_mean": mean_features(gen_notes),
            "distribution_vs_reference": metrics.compare_distributions(gen_notes, ref_notes),
            "diversity": metrics.diversity(gen_notes),
            "copy_vs_train": copy_stats(index, gen_notes),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        report["runs"][run_dir.name] = block

        out_dir = run_dir / "eval"
        sample_dir = out_dir / f"samples_{args.split}_{args.checkpoint}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        for k, (p, c) in enumerate(list(zip(picks, conts, strict=True))[: args.save_samples]):
            stem = f"{k:02d}_{Path(p['file']).stem[:40]}"
            tok.decode_to_file(p["prompt"] + c, sample_dir / f"{stem}_model.mid")
            tok.decode_to_file(p["prompt"] + p["reference"], sample_dir / f"{stem}_real.mid")
        del lm
        torch.cuda.empty_cache()

        b = block
        print(f"\n== {run_dir.name} ({args.checkpoint})")
        print(f"  {args.split} loss {b[f'{args.split}_loss']['loss']}  ppl {b[f'{args.split}_loss']['perplexity']}  "
              f"acc {b[f'{args.split}_loss']['accuracy']}")
        print(f"  generation {b['generation']['tokens_per_s']} tok/s ({b['generation']['seconds']} s)")
        print(f"  validity {b['validity_rate']} (real {report['reference']['validity_rate']})  "
              f"token errors {b['token_error_rate']} (real {report['reference']['token_error_rate']})")
        oa = {k: v["overlap_area"] for k, v in b["distribution_vs_reference"].items()}
        print(f"  overlap with real continuations: {oa}")
        print(f"  diversity {b['diversity']}  (real {report['reference']['diversity']})")
        print(f"  copy vs train {b['copy_vs_train']}  (real {report['reference']['copy_vs_train']})")

    out = Path(args.run[0]).resolve() / "eval" / f"eval_{args.split}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
