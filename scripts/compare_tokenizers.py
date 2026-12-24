"""Compare tokenizer configurations by round-trip fidelity and sequence length.

Uses a fixed random sample of TRAIN files only (no validation/test peeking). For each config:
vocab size, tokens per second of music, onset/duration error after encode->decode, note loss.

  .venv\\Scripts\\python.exe scripts\\compare_tokenizers.py [--n 60] [--seed 0]
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import symusic  # noqa: E402

from neurosonic.tokenization.miditok_tok import MiditokTokenizer, TokenizerSpec  # noqa: E402

CONFIGS = {
    "remi_8":  TokenizerSpec("remi", {"0_4": 8, "4_12": 4}),
    "remi_16": TokenizerSpec("remi", {"0_4": 16, "4_12": 4}),
    "remi_32": TokenizerSpec("remi", {"0_4": 32, "4_12": 8}),
    "tsd_16":  TokenizerSpec("tsd", {"0_4": 16, "4_12": 4}),
    "tsd_32":  TokenizerSpec("tsd", {"0_4": 32, "4_12": 8}),
}


def notes_sec(score):
    s = score.to("second")
    return [(n.time, n.duration, n.pitch) for t in s.tracks for n in t.notes]


def compare(ref, got):
    """Per reference note: |onset error| to the nearest decoded note of the same pitch."""
    by_pitch = defaultdict(list)
    for t, d, p in got:
        by_pitch[p].append((t, d))
    for v in by_pitch.values():
        v.sort()
    on_err, dur_err = [], []
    for t, d, p in ref:
        cand = by_pitch.get(p)
        if not cand:
            continue
        ts = [c[0] for c in cand]
        i = bisect.bisect_left(ts, t)
        best = min((cand[j] for j in (i - 1, i) if 0 <= j < len(cand)), key=lambda c: abs(c[0] - t))
        on_err.append(abs(best[0] - t))
        dur_err.append(abs(best[1] - d))
    return on_err, dur_err


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    splits = json.loads((ROOT / "manifests" / "maestro-v3.0.0" / "splits.json").read_text())["strict"]
    train = sorted(k for k, v in splits.items() if v == "train")
    sample = random.Random(args.seed).sample(train, args.n)
    root = ROOT / "maestro-v3.0.0"
    scores = [symusic.Score(str(root / f)) for f in sample]

    results = {}
    for name, spec in CONFIGS.items():
        tok = MiditokTokenizer(spec)
        n_tok = n_notes_ref = n_notes_got = 0
        secs = 0.0
        on_all, dur_all, errs = [], [], []
        t0 = time.perf_counter()
        for sc in scores:
            pre = tok.preprocess(sc)
            ref = notes_sec(pre)
            ids = tok.encode_score(sc)
            got = notes_sec(tok.decode_score(ids))
            on, du = compare(ref, got)
            on_all += on
            dur_all += du
            n_tok += len(ids)
            n_notes_ref += len(ref)
            n_notes_got += len(got)
            secs += pre.to("second").end()
            errs.append(tok.token_errors(ids))
        dt = time.perf_counter() - t0
        results[name] = {
            "kind": spec.kind, "beat_res": spec.beat_res, "vocab": tok.vocab_size,
            "tokens_per_s_music": round(n_tok / secs, 1),
            "tokens_per_note": round(n_tok / n_notes_ref, 2),
            "seconds_per_512_tokens": round(512 / (n_tok / secs), 1),
            "note_retention": round(n_notes_got / n_notes_ref, 4),
            "onset_err_ms_mean": round(1000 * statistics.fmean(on_all), 2),
            "onset_err_ms_p95": round(1000 * pct(on_all, 0.95), 2),
            "dur_err_ms_median": round(1000 * statistics.median(dur_all), 1),
            "token_error_rate": round(statistics.fmean(errs), 5),
            "encode_decode_s": round(dt, 1),
        }
        r = results[name]
        print(f"{name:8s} vocab={r['vocab']:4d} tok/s={r['tokens_per_s_music']:6.1f} "
              f"tok/note={r['tokens_per_note']:4.2f} 512tok={r['seconds_per_512_tokens']:5.1f}s "
              f"keep={r['note_retention']:.4f} onset mean/p95={r['onset_err_ms_mean']:5.2f}/{r['onset_err_ms_p95']:5.2f}ms "
              f"dur med={r['dur_err_ms_median']:5.1f}ms errs={r['token_error_rate']} ({r['encode_decode_s']}s)")

    out = ROOT / "runs" / "benchmarks" / f"tokenizer_compare_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"files": sample, "seed": args.seed, "results": results}, indent=2))
    print("saved", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
