"""Evaluate trained checkpoints with identical prompts, seeds and metrics (M3).

For each held-out file a prompt is cut at a bar boundary about a third of the way in; the model
continues it and the *real* continuation of the same length is the reference. Everything is
reported for both, so each number has a "real music" baseline next to it:

  * token-level loss / perplexity / accuracy on the whole split
  * validity and grammar-error rate of the continuations
  * musical features (means), distribution overlap with the reference continuations
  * repetition, between-sample diversity
  * copy detection vs TRAIN melodies (12-note interval n-grams), for generated AND reference

Conditioned caches (M7): each prompt keeps its file's control prefix [BOS, controls, cond:end],
loss is also reported per source, --source restricts prompts and loss to one dataset, and a
conditioning-adherence test generates from each prefix alone (no music) and compares the
instrument families produced with those requested. Its baseline is the start of the real piece.

  .venv\\Scripts\\python.exe scripts\\evaluate.py --run runs\\<run_a> [--run runs\\<run_b>] \\
      [--split validation] [--num-prompts 48] [--prompt-tokens 256] [--new-tokens 1024] \\
      [--source maestro|lakh]
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
from neurosonic.data.neardup import NgramSets, best_matches
from neurosonic.envfile import resolve
from neurosonic.eval import metrics
from neurosonic.inference.loader import load_model
from neurosonic.inference.sampling import SamplingConfig, generate
from neurosonic.midi_io import notes_from_score
from neurosonic.tokenization import conditioning as cond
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


def pick_prompts(split: TokenSplit, bar_id: int, n: int, prompt_len: int, cont_len: int,
                 source: str | None = None):
    """Deterministic: n files evenly spaced over the (id-sorted) split; cut at a Bar token near
    one third of each file's music. Files too short for prompt + continuation are skipped. With a
    control prefix of P tokens, the prompt is the prefix followed by prompt_len music tokens."""
    picks = []
    cand = [i for i, e in enumerate(split.index) if source is None or e["id"].startswith(source + ":")]
    if not cand:
        return picks
    idx = np.linspace(0, len(cand) - 1, min(n * 2, len(cand))).round().astype(int)
    for i in (cand[k] for k in dict.fromkeys(idx.tolist())):
        seq = np.asarray(split.sequence(i))
        P = split.index[i].get("prefix", 0)
        if len(seq) - P < prompt_len + cont_len + 2:
            continue
        lo = P + (len(seq) - P) // 3
        bars = np.flatnonzero(seq[lo: len(seq) - prompt_len - cont_len] == bar_id)
        start = lo + int(bars[0]) if len(bars) else lo
        picks.append({"file": split.index[i]["id"], "start": start, "prefix_len": P,
                      "prompt": seq[:P].tolist() + seq[start: start + prompt_len].tolist(),
                      "reference": seq[start + prompt_len: start + prompt_len + cont_len].tolist(),
                      "opening": seq[P: P + cont_len].tolist()})
        if len(picks) == n:
            break
    return picks


def sources_of(split: TokenSplit) -> list[str]:
    return sorted({e["id"].split(":", 1)[0] for e in split.index if ":" in e["id"]})


def adherence(lm, picks, cfg: SamplingConfig, device) -> dict:
    """Generate from each pick's control prefix alone; compare inst:* families produced with
    those requested, overall and by style. Baseline: the real opening of the same piece."""
    tok = lm.tokenizer
    prefixes = [p["prompt"][: p["prefix_len"]] for p in picks]
    gens = generate_grouped(lm.model, prefixes, cfg, device)

    def fams(ids) -> set:
        return set(cond.instrument_controls(tok.decode_score(ids)))

    out: dict = {"by_style": {}}
    req = [{c for c in cond.controls_in(tok, pre) if c.startswith("inst:")} for pre in prefixes]
    gen = [fams(pre + g) for pre, g in zip(prefixes, gens, strict=True)]
    real = [fams(pre + p["opening"]) for pre, p in zip(prefixes, picks, strict=True)]
    style = [cond.group(cond.controls_in(tok, pre)).get("style", ["?"])[0] for pre in prefixes]
    out["model"], out["real_opening"] = cond.set_scores(req, gen), cond.set_scores(req, real)
    for st in sorted(set(style)):
        k = [i for i, x in enumerate(style) if x == st]
        out["by_style"][st] = {"model": cond.set_scores([req[i] for i in k], [gen[i] for i in k]),
                               "real_opening": cond.set_scores([req[i] for i in k], [real[i] for i in k]),
                               "drums_rate_model": round(sum(cond.DRUMS in gen[i] for i in k) / len(k), 4),
                               "drums_rate_real": round(sum(cond.DRUMS in real[i] for i in k) / len(k), 4)}
    return out


@torch.no_grad()
def split_loss(model, cache_dir, split, seq_len, pad_id, device, batch=64, max_windows=None,
               source=None) -> dict:
    ds = SequentialWindowDataset(cache_dir, split, seq_len, pad_id, max_windows, source=source)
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


def _train_grams(job: tuple[str, int, int, int]) -> list[tuple[str, np.ndarray]]:
    """Worker: melody n-grams of train files [lo, hi), decoded with the cache's own tokenizer."""
    from neurosonic.tokenization.base import load_tokenizer

    cache_dir, lo, hi, n = job
    tok = load_tokenizer(Path(cache_dir))
    split = TokenSplit.load(Path(cache_dir), "train")
    return [(split.index[i]["id"],
             metrics.melody_ngrams(notes_from_score(tok.decode_score(split.sequence(i).tolist())), n))
            for i in range(lo, hi)]


def build_train_index(cache_dir: Path, n: int, workers: int) -> tuple[metrics.NgramIndex, NgramSets]:
    """Interval n-gram index over all TRAIN pieces, from the same tokens the model saw, plus the
    per-file n-gram sets for single-file matching. Built in parallel and stored next to the cache
    (eval_ngrams_n<n>.npz), so later evaluations of models on the same cache reuse it."""
    path = cache_dir / f"eval_ngrams_n{n}.npz"
    if path.is_file():
        z = np.load(path, allow_pickle=False)
        ids, off, grams = z["ids"].tolist(), z["offsets"], z["grams"]
        rows = [(ids[k], grams[off[k]: off[k + 1]]) for k in range(len(ids))]
    else:
        from concurrent.futures import ProcessPoolExecutor

        total = len(TokenSplit.load(cache_dir, "train"))
        jobs = [(str(cache_dir), lo, min(lo + 100, total), n) for lo in range(0, total, 100)]
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for part in ex.map(_train_grams, jobs) for r in part]
        off = np.cumsum([0] + [len(g) for _, g in rows])
        np.savez(path, ids=np.array([i for i, _ in rows]), offsets=off,
                 grams=np.concatenate([g for _, g in rows]) if rows else np.zeros(0, np.int64))
    idx, sets = metrics.NgramIndex(n=n), NgramSets()
    idx.add_grams([g for _, g in rows])
    for fid, g in rows:
        sets.add(fid, g)
    return idx, sets


def generate_grouped(model, prompts: list[list[int]], cfg: SamplingConfig, device) -> list[list[int]]:
    """The batched sampler needs equal-length prompts; conditioned prompts differ in prefix length,
    so generate one batch per length (a single batch, as before, when all lengths match)."""
    groups: dict[int, list[int]] = {}
    for k, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(k)
    out: list[list[int]] = [[] for _ in prompts]
    for _, ks in sorted(groups.items()):
        for k, c in zip(ks, generate(model, [prompts[k] for k in ks], cfg, device), strict=True):
            out[k] = c
    return out


MAX_DF = 20   # n-grams in more than this many training files (trills, scales) do not identify a piece


def file_matches(sets: NgramSets, stop, note_sets, n: int) -> list[dict | None]:
    """Per continuation: the single training file sharing the largest fraction of its informative
    n-grams; shared_fraction 0 when it shares none; None when it has fewer than 20 informative
    n-grams (too short or too repetitive to judge)."""
    q = {str(k): np.unique(metrics.melody_ngrams(x, n)) for k, x in enumerate(note_sets) if len(x)}
    refs = dict(zip(sets.ids, sets.sets, strict=True))
    found = {m.query: m for m in best_matches(q, refs, stop)}
    out: list[dict | None] = []
    for k in range(len(note_sets)):
        key = str(k)
        if key in found:
            out.append({"file": found[key].reference, "shared_fraction": float(found[key].shared_fraction)})
        elif key in q and len(np.setdiff1d(q[key], stop, assume_unique=True)) >= 20:
            out.append({"file": None, "shared_fraction": 0.0})
        else:
            out.append(None)
    return out


def degeneration(note_sets) -> dict:
    alt = [metrics.longest_alternation(x) for x in note_sets if len(x)]
    return {"longest_alternation_max": int(max(alt, default=0)),
            "longest_alternation_median": float(statistics.median(alt)) if alt else 0.0,
            "samples_alternation_over_32": int(sum(a > 32 for a in alt))}


def match_summary(m: list[dict | None]) -> dict:
    v = [x["shared_fraction"] for x in m if x]
    return {"max_shared_fraction": float(max(v, default=0.0)),
            "mean_shared_fraction": round(statistics.fmean(v), 4) if v else 0.0,
            "samples_over_0.3": int(sum(x > 0.3 for x in v)), "judged": len(v)}


def copy_stats(idx: metrics.NgramIndex, note_sets) -> dict:
    rs = [idx.copied_fraction(n) for n in note_sets if len(n)]
    if not rs:
        return {}
    return {"copied_fraction_mean": round(statistics.fmean(r["copied_fraction"] for r in rs), 4),
            "copied_fraction_max": round(max(r["copied_fraction"] for r in rs), 4),
            "longest_copied_run_notes_max": max(r["longest_copied_run_notes"] for r in rs),
            "longest_copied_run_notes_median": statistics.median(r["longest_copied_run_notes"] for r in rs)}


def _jsonable(o):
    """numpy scalars/arrays that slip into the report."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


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
    ap.add_argument("--max-alternation", type=int, default=0,
                    help="trill limit in pitch tokens (0 = off); see inference.sampling")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--source", default=None, help="only files whose id starts with '<source>:'")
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
            picks = pick_prompts(split, tok.tok["Bar_None"], args.num_prompts, args.prompt_tokens,
                                 args.new_tokens, args.source)
            if not picks:
                raise SystemExit(f"no {args.split} files long enough (source={args.source})")
            ref_notes = [continuation_notes(tok, p["prompt"], p["reference"]) for p in picks]
            print(f"building train {args.ngram}-gram index …", flush=True)
            index, sets = build_train_index(cache_dir, args.ngram, args.workers)
            stop = sets.stopgrams(MAX_DF)
            ref_match = file_matches(sets, stop, ref_notes, args.ngram)
            shared = {"cache": cache_dir, "picks": picks, "ref_notes": ref_notes, "index": index,
                      "sets": sets, "stop": stop}
            reference_block = {
                "token_error_rate": round(statistics.fmean(tok.token_errors(p["reference"]) for p in picks), 5),
                "validity_rate": round(statistics.fmean(metrics.validity(n)["valid"] for n in ref_notes), 4),
                "features_mean": mean_features(ref_notes),
                "diversity": metrics.diversity(ref_notes),
                "copy_vs_train": copy_stats(index, ref_notes),
                "single_file_match": match_summary(ref_match) | {"max_df": MAX_DF, "stopgrams": len(stop)},
                "degeneration": degeneration(ref_notes),
            }
            report["reference"] = {"cache": str(cache_dir), "prompts": len(picks), "source": args.source,
                                   "files": [p["file"] for p in picks], "train_ngrams": len(index),
                                   **reference_block}
        picks, ref_notes, index = shared["picks"], shared["ref_notes"], shared["index"]
        sets, stop = shared["sets"], shared["stop"]

        loss = split_loss(lm.model, cache_dir, args.split, lm.cfg.data.seq_len, tok.pad_id, device,
                          source=args.source)
        srcs = sources_of(TokenSplit.load(cache_dir, args.split))
        loss_by_source = ({s_: split_loss(lm.model, cache_dir, args.split, lm.cfg.data.seq_len,
                                          tok.pad_id, device, source=s_) for s_ in srcs}
                          if len(srcs) > 1 and args.source is None else None)
        controls = sorted(getattr(tok, "control_ids", {}).values())
        cfg = SamplingConfig(max_new_tokens=args.new_tokens, temperature=args.temperature,
                             top_p=args.top_p, seed=args.seed, eos_id=tok.eos_id,
                             forbid_ids=[tok.pad_id, tok.bos_id, *controls],
                             max_alternation=args.max_alternation,
                             pitch_of=tok.pitch_table()[0] if args.max_alternation else None,
                             context_limit=None if lm.cfg.model.type == "lstm" else lm.cfg.data.seq_len)
        tg = time.perf_counter()
        conts = generate_grouped(lm.model, [p["prompt"] for p in picks], cfg, device)
        gen_s = time.perf_counter() - tg
        gen_notes = [continuation_notes(tok, p["prompt"], c) for p, c in zip(picks, conts, strict=True)]

        block = {
            "checkpoint": lm.info() | {"tokenizer": None},
            f"{args.split}_loss": loss,
            f"{args.split}_loss_by_source": loss_by_source,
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
            "single_file_match": match_summary(gen_match := file_matches(sets, stop, gen_notes, args.ngram)),
            "degeneration": degeneration(gen_notes),
            "per_sample": [
                {"file": p["file"], "valid": metrics.validity(n)["valid"],
                 "invalid_reasons": metrics.validity(n)["reasons"],
                 **({k: v for k, v in index.copied_fraction(n).items() if k != "ngrams"} if len(n) else {}),
                 "longest_alternation": metrics.longest_alternation(n) if len(n) else 0,
                 "best_train_match": gm}
                for p, n, gm in zip(picks, gen_notes, gen_match, strict=True)],
            "conditioning_adherence": adherence(lm, picks, cfg, device) if controls else None,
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
        for s_, v in (b[f"{args.split}_loss_by_source"] or {}).items():
            print(f"    {s_}: loss {v['loss']}  acc {v['accuracy']}  tokens {v['tokens']:,}")
        print(f"  generation {b['generation']['tokens_per_s']} tok/s ({b['generation']['seconds']} s)")
        print(f"  validity {b['validity_rate']} (real {report['reference']['validity_rate']})  "
              f"token errors {b['token_error_rate']} (real {report['reference']['token_error_rate']})")
        oa = {k: v["overlap_area"] for k, v in b["distribution_vs_reference"].items()}
        print(f"  overlap with real continuations: {oa}")
        print(f"  diversity {b['diversity']}  (real {report['reference']['diversity']})")
        print(f"  copy vs train {b['copy_vs_train']}  (real {report['reference']['copy_vs_train']})")
        print(f"  single-file match {b['single_file_match']}  (real {report['reference']['single_file_match']})")
        print(f"  degeneration {b['degeneration']}  (real {report['reference']['degeneration']})")
        if b["conditioning_adherence"]:
            a = b["conditioning_adherence"]
            print(f"  instrument adherence: model {a['model']}  (real opening {a['real_opening']})")
            for st, v in a["by_style"].items():
                print(f"    {st}: model F1 {v['model']['f1']} exact {v['model']['exact_match']}  "
                      f"real F1 {v['real_opening']['f1']}  drums {v['drums_rate_model']} vs {v['drums_rate_real']}")

    out = Path(args.run[0]).resolve() / "eval" / f"eval_{args.split}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=_jsonable), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
