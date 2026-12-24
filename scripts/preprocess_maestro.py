"""M1: tokenize MAESTRO into a versioned token cache.

Requires manifests from scripts/inventory_maestro.py. The cache id is derived from the tokenizer
spec, the dataset file-list hash and the split scheme, so re-running with identical inputs reuses
the cache and any change produces a new one.

  .venv\\Scripts\\python.exe scripts\\preprocess_maestro.py [--scheme strict] [--kind remi] [--res 16]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurosonic.tokenization.cache import cache_id, write_cache_meta, write_split  # noqa: E402
from neurosonic.tokenization.miditok_tok import MiditokTokenizer, TokenizerSpec  # noqa: E402

PRESETS = {8: {"0_4": 8, "4_12": 4}, 16: {"0_4": 16, "4_12": 4}, 32: {"0_4": 32, "4_12": 8}}
_TOK: MiditokTokenizer | None = None


def _init(spec_d: dict) -> None:
    global _TOK
    spec_d = dict(spec_d)
    spec_d["pitch_range"] = tuple(spec_d["pitch_range"])
    _TOK = MiditokTokenizer(TokenizerSpec(**spec_d))


def _encode(path: str) -> list[int]:
    return _TOK.encode_file(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="maestro-v3.0.0")
    ap.add_argument("--scheme", default="strict", choices=["strict", "official"])
    ap.add_argument("--kind", default="remi", choices=["remi", "tsd"])
    ap.add_argument("--res", type=int, default=16, choices=sorted(PRESETS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    man = ROOT / "manifests" / args.dataset
    splits = json.loads((man / "splits.json").read_text(encoding="utf-8"))
    assignment: dict[str, str] = splits[args.scheme]
    spec = TokenizerSpec(kind=args.kind, beat_res=PRESETS[args.res])
    tok = MiditokTokenizer(spec)
    cid = cache_id(tok.config(), splits["file_list_sha256"], args.scheme)
    out = ROOT / "data" / "processed" / args.dataset / cid
    if (out / "cache.json").exists() and not args.force:
        print(f"cache exists: {out.relative_to(ROOT)} (use --force to rebuild)")
        return 0

    t0 = time.perf_counter()
    root = ROOT / args.dataset
    files = sorted(assignment)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(spec.to_dict(),)) as ex:
        seqs = dict(zip(files, ex.map(_encode, [str(root / f) for f in files], chunksize=8)))

    stats = {}
    for split in ("train", "validation", "test"):
        part = {f: seqs[f] for f in files if assignment[f] == split}
        stats[split] = write_split(out, split, part, tok.vocab_size)
    tok.save(out)
    meta = {
        "dataset": args.dataset, "split_scheme": args.scheme, "cache_id": cid,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "file_list_sha256": splits["file_list_sha256"],
        "tokenizer_type": spec.kind, "tokenizer": tok.config(),
        "vocab_size": tok.vocab_size, "pad_id": tok.pad_id, "bos_id": tok.bos_id, "eos_id": tok.eos_id,
        "splits": stats, "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    write_cache_meta(out, meta)
    print(f"cache: {out.relative_to(ROOT)}  vocab={tok.vocab_size}  ({meta['elapsed_s']} s)")
    for s, st in stats.items():
        print(f"  {s:10s} files={st['files']:4d} tokens={st['tokens']:>10,} "
              f"len min/mean/max={st['min_len']}/{st['mean_len']}/{st['max_len']} dtype={st['dtype']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
