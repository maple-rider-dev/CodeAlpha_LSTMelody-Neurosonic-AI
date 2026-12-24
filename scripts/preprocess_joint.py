"""M7/M8: tokenize MAESTRO (strict split) and Lakh MIDI Clean (strict split) into one conditioned,
multi-instrument token cache.

One tokenizer for both: REMI with 16 steps per beat, a Program token per note (drums included),
tempo and time-signature tokens, and a conditioning prefix per piece:

    [BOS, style:<maestro|lakh>, (composer:<name>), inst:<family>..., cond:end, music..., EOS]

* style: which dataset the piece comes from (classical piano performance vs. pop/rock arrangement).
* composer (MAESTRO only): the 12 composers with the most training files, others "composer:other".
* inst: the General MIDI instrument families that have notes in the piece, plus inst:drums.

File ids are "maestro:<path>" and "lakh:<path>", so training can weight the two sources.
Requires manifests from inventory_maestro.py and inventory_lakh.py.

  .venv\\Scripts\\python.exe scripts\\preprocess_joint.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import symusic

from neurosonic.data.maestro import load_metadata
from neurosonic.data.splits import normalize_key
from neurosonic.tokenization.cache import cache_id, write_cache_meta, write_split
from neurosonic.tokenization.miditok_tok import COND_END, MiditokTokenizer, TokenizerSpec

FAMILIES = ["piano", "chromatic", "organ", "guitar", "bass", "strings", "ensemble", "brass",
            "reed", "pipe", "synth_lead", "synth_pad", "synth_fx", "ethnic", "percussive", "sfx"]
N_COMPOSERS = 12
DATASET = "joint-maestro-lakh"
_TOK: MiditokTokenizer | None = None


def composer_name(composer: str) -> str:
    return normalize_key(composer.split("/")[0]).split()[-1]


def instrument_controls(score: symusic.Score) -> list[str]:
    fams = sorted({t.program // 8 for t in score.tracks if len(t.notes) and not t.is_drum})
    out = [f"inst:{FAMILIES[f]}" for f in fams]
    if any(len(t.notes) and t.is_drum for t in score.tracks):
        out.append("inst:drums")
    return out


def build_spec(composers: list[str]) -> TokenizerSpec:
    controls = (["style:maestro", "style:lakh"]
                + [f"composer:{c}" for c in composers] + ["composer:other"]
                + [f"inst:{f}" for f in FAMILIES] + ["inst:drums", COND_END])
    return TokenizerSpec(beat_res={"0_4": 16, "4_12": 4}, sustain_to_duration=True, merge_tracks=False,
                         use_programs=True, use_tempos=True, use_time_signatures=True,
                         control_tokens=controls)


def _init(spec_d: dict) -> None:
    global _TOK
    _TOK = MiditokTokenizer(TokenizerSpec.from_dict(spec_d))


def _encode(job: tuple[str, str, list[str]]):
    fid, path, base_controls = job
    try:
        score = symusic.Score(path)
        ids, P = _TOK.encode_with_prefix(score, base_controls + instrument_controls(score))
    except Exception as e:  # recorded per file, never silently
        return fid, None, 0, f"{type(e).__name__}: {e}"[:200]
    if len(ids) - P < 32:
        return fid, None, 0, "fewer than 32 music tokens"
    return fid, ids, P, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maestro", default=os.environ.get("NEUROSONIC_MAESTRO_DIR", "maestro-v3.0.0"))
    ap.add_argument("--lakh", default="datasets/lakh-midi-v0.1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    m_root, l_root = (ROOT / args.maestro).resolve(), (ROOT / args.lakh).resolve()

    m_splits = json.loads((ROOT / "manifests" / m_root.name / "splits.json").read_text(encoding="utf-8"))
    l_splits = json.loads((ROOT / "manifests" / l_root.name / "splits.json").read_text(encoding="utf-8"))
    meta = {e.midi: e for e in load_metadata(m_root)}
    m_assign, l_assign = m_splits["strict"], l_splits["strict"]

    train_counts = Counter(composer_name(meta[p].composer) for p, s in m_assign.items() if s == "train")
    composers = [c for c, _ in train_counts.most_common(N_COMPOSERS)]
    spec = build_spec(composers)
    tok = MiditokTokenizer(spec)
    files_hash = hashlib.sha256(
        (m_splits["file_list_sha256"] + l_splits["file_list_sha256"]).encode()).hexdigest()
    cid = cache_id(tok.config(), files_hash, "strict")
    out = ROOT / "data" / "processed" / DATASET / cid
    if (out / "cache.json").exists() and not args.force:
        print(f"cache exists: {out.relative_to(ROOT)} (use --force to rebuild)")
        return 0

    jobs, split_of = [], {}
    for p, s in m_assign.items():
        c = composer_name(meta[p].composer)
        fid = f"maestro:{p}"
        jobs.append((fid, str(m_root / p), ["style:maestro", f"composer:{c if c in composers else 'other'}"]))
        split_of[fid] = s
    for p, s in l_assign.items():
        fid = f"lakh:{p}"
        jobs.append((fid, str(l_root / p), ["style:lakh"]))
        split_of[fid] = s

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(spec.to_dict(),)) as ex:
        results = list(ex.map(_encode, jobs, chunksize=16))
    failed = {fid: err for fid, ids, _, err in results if err}
    seqs = {fid: ids for fid, ids, _, err in results if not err}
    prefix = {fid: P for fid, _, P, err in results if not err}

    stats = {}
    for split in ("train", "validation", "test"):
        part = [f for f in seqs if split_of[f] == split]
        stats[split] = write_split(out, split, {f: seqs[f] for f in part}, tok.vocab_size,
                                   {f: prefix[f] for f in part})
        stats[split]["tokens_by_source"] = {
            src: sum(len(seqs[f]) for f in part if f.startswith(src + ":")) for src in ("maestro", "lakh")}
        stats[split]["files_by_source"] = {
            src: sum(f.startswith(src + ":") for f in part) for src in ("maestro", "lakh")}
    tok.save(out)
    inst_counts = Counter(t for f in seqs if split_of[f] == "train"
                          for t in seqs[f][1:prefix[f] - 1]
                          if t - tok.base_vocab_size < len(spec.control_tokens))
    names = {v: k for k, v in tok.control_ids.items()}
    write_cache_meta(out, {
        "dataset": DATASET, "split_scheme": "strict", "cache_id": cid,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sources": {"maestro": {"dir": m_root.name, "file_list_sha256": m_splits["file_list_sha256"]},
                    "lakh": {"dir": l_root.name, "file_list_sha256": l_splits["file_list_sha256"]}},
        "file_list_sha256": files_hash,
        "tokenizer_type": spec.kind, "tokenizer": tok.config(),
        "vocab_size": tok.vocab_size, "pad_id": tok.pad_id, "bos_id": tok.bos_id, "eos_id": tok.eos_id,
        "control_tokens": spec.control_tokens, "composers": composers,
        "train_control_counts": {names[i]: n for i, n in sorted(inst_counts.items())},
        "failed": failed, "splits": stats, "elapsed_s": round(time.perf_counter() - t0, 1),
    })
    print(f"cache: {out.relative_to(ROOT)}  vocab={tok.vocab_size} (base {tok.base_vocab_size} + "
          f"{len(spec.control_tokens)} controls)  {time.perf_counter() - t0:.0f} s  failed={len(failed)}")
    print(f"composers: {composers}")
    for s, st in stats.items():
        print(f"  {s:10s} files={st['files']:6d} {st['files_by_source']} tokens={st['tokens']:>12,} "
              f"{st['tokens_by_source']} len mean/max={st['mean_len']}/{st['max_len']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
