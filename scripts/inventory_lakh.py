"""M7: validate the Lakh MIDI Clean subset and build leakage-safe splits.

Input: the extracted dataset (``datasets/lakh-midi-v0.1/``: ``files/`` and
``extract_manifest.jsonl``, see ``neurosonic.data.lakh``). Read-only with respect to it. Writes:
  data/inventory/lakh-midi-v0.1/files.jsonl   per-file metadata              (gitignored)
  manifests/lakh-midi-v0.1/summary.json       summary, drops and their reasons (tracked)
  manifests/lakh-midi-v0.1/splits.json        path -> split                   (tracked)
  manifests/lakh-midi-v0.1/license.json       license / attribution           (tracked)

Leakage rules, applied in order (a dropped file is recorded with its reason, never moved):
 1. corrupt, empty, too short (< 30 notes or < 10 s) or too long (> 20 min): dropped.
 2. Song groups (same artist+title, same title, identical notes) are split by hash, ~90/5/5.
 3. Near-duplicates across splits: a validation/test file sharing >= NEAR_DUP of its melody
    n-grams with one file of a lower-priority split removes that file (priority test >
    validation > train).
 4. MAESTRO: Lakh files whose artist is a composer in MAESTRO are dropped, so a joint model never
    sees another version of a MAESTRO validation/test piece, and melody n-gram matches against
    MAESTRO validation/test files are dropped too.

Usage:  .venv\\Scripts\\python.exe scripts\\inventory_lakh.py [--root datasets/lakh-midi-v0.1]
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurosonic.data.inventory import analyze_midi, summarize
from neurosonic.data.lakh import group_entries, hash_split, load_manifest
from neurosonic.data.licenses import LAKH
from neurosonic.data.maestro import load_metadata
from neurosonic.data.neardup import NgramSets, best_matches
from neurosonic.data.splits import normalize_key
from neurosonic.eval.metrics import melody_ngrams
from neurosonic.midi_io import load_notes

MIN_NOTES, MIN_SECONDS, MAX_SECONDS = 30, 10.0, 20 * 60
NEAR_DUP = 0.30          # shared fraction of informative melody n-grams
MAX_DF = 50              # n-grams in more than this many files are uninformative
NGRAM = 12
PRIORITY = {"test": 0, "validation": 1, "train": 2}


def _analyze(args):
    full, rel = args
    info = analyze_midi(full, rel)
    grams = None
    if info.status in ("ok", "suspect"):
        try:
            grams = melody_ngrams(load_notes(full), NGRAM)
        except Exception:  # analysed fine but notes unreadable: keep metadata, skip n-grams
            grams = None
    return info, grams


def _maestro_grams(args):
    full, rel = args
    return rel, melody_ngrams(load_notes(full), NGRAM)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/lakh-midi-v0.1")
    ap.add_argument("--maestro", default=os.environ.get("NEUROSONIC_MAESTRO_DIR", "maestro-v3.0.0"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    root = (ROOT / args.root).resolve()
    maestro_root = (ROOT / args.maestro).resolve()
    name = root.name
    t0 = time.perf_counter()

    entries = load_manifest(root)
    by_path = {e.path: e for e in entries}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_analyze, [(str(root / e.path), e.path) for e in entries], chunksize=32))
    infos = {i.path: i for i, _ in results}
    grams = {i.path: g for i, g in results if g is not None}
    print(f"analysed {len(infos)} files in {time.perf_counter() - t0:.0f} s")

    # 1. quality
    dropped: dict[str, str] = {}
    for p, i in infos.items():
        if i.status in ("corrupt", "empty"):
            dropped[p] = i.status
        elif (i.n_notes or 0) < MIN_NOTES or (i.duration_s or 0) < MIN_SECONDS:
            dropped[p] = "too_short"
        elif (i.duration_s or 0) > MAX_SECONDS:
            dropped[p] = "too_long"

    # 4a. MAESTRO composers (conservative, by surname token)
    maestro = load_metadata(maestro_root)
    surnames = {normalize_key(part).split()[-1] for e in maestro for part in e.composer.split("/")
                if normalize_key(part)}
    composer_hits = Counter()
    for e in entries:
        if e.path in dropped:
            continue
        hit = surnames & set(normalize_key(e.artist).split())
        if hit:
            dropped[e.path] = f"artist matches MAESTRO composer ({sorted(hit)[0]})"
            composer_hits[e.artist] += 1

    # 2. groups and hash splits
    keep = [e for e in entries if e.path not in dropped]
    groups = group_entries(keep, {e.path: infos[e.path].content_hash for e in keep})
    split = {e.path: hash_split(groups[e.path]) for e in keep}

    # 3. near-duplicates across Lakh splits (by melody), stop-grams from all kept files
    sets = NgramSets()
    for p in split:
        if p in grams:
            sets.add(p, grams[p])
    lakh_sets = dict(zip(sets.ids, sets.sets, strict=True))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        m_jobs = [(str(maestro_root / e.midi), e.midi) for e in maestro]
        m_grams = dict(ex.map(_maestro_grams, m_jobs, chunksize=8))
    m_split = {e.midi: e.split for e in maestro}
    for p, g in m_grams.items():
        sets.add("maestro:" + p, g)
    stop = sets.stopgrams(MAX_DF)

    near: list[dict] = []
    def resolve(query_split: str, ref_split: str):
        q = {p: s for p, s in lakh_sets.items() if split.get(p) == query_split}
        r = {p: s for p, s in lakh_sets.items() if split.get(p) == ref_split}
        for m in best_matches(q, r, stop):
            if m.shared_fraction >= NEAR_DUP and m.reference in split and m.query in split:
                loser = m.reference if PRIORITY[ref_split] > PRIORITY[query_split] else m.query
                near.append({"query": m.query, "reference": m.reference, "shared": m.shared_fraction,
                             "dropped": loser})
                dropped[loser] = f"near-duplicate of {query_split if loser == m.reference else ref_split} file"
                split.pop(loser, None)
    resolve("test", "validation")
    resolve("test", "train")
    resolve("validation", "train")

    # 4b. melody matches against MAESTRO validation/test (Lakh file as the query)
    m_eval = {"maestro:" + p: np.unique(g) for p, g in m_grams.items()
              if m_split[p] in ("validation", "test")}
    maestro_matches = []
    for m in best_matches({p: s for p, s in lakh_sets.items() if p in split}, m_eval, stop):
        if m.shared_fraction >= NEAR_DUP:
            maestro_matches.append({"lakh": m.query, "maestro": m.reference[8:], "shared": m.shared_fraction})
            dropped[m.query] = "melody matches a MAESTRO validation/test file"
            split.pop(m.query, None)

    # leakage re-check: no group in two splits
    final_groups = {p: groups[p] for p in split}
    seen: dict[str, set[str]] = {}
    for p, s in split.items():
        seen.setdefault(final_groups[p], set()).add(s)
    leaks = [g for g, s in seen.items() if len(s) > 1]
    if leaks:
        print(f"ERROR: groups in more than one split: {leaks[:5]}")
        return 1

    counts = Counter(split.values())
    kept_infos = [infos[p] for p in split]
    hours = {s: round(sum(infos[p].duration_s or 0 for p, sp in split.items() if sp == s) / 3600, 2)
             for s in ("train", "validation", "test")}
    file_list_hash = hashlib.sha256("\n".join(f"{p}:{infos[p].sha256}" for p in sorted(infos)).encode()).hexdigest()
    reasons = Counter(r.split(" (")[0] for r in dropped.values())
    summary = {
        "dataset": name,
        "subset": "Clean MIDI (clean_midi.tar.gz)",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "file_list_sha256": file_list_hash,
        "files": len(entries),
        "artists": len({e.artist for e in entries}),
        "midi_all": summarize(list(infos.values())),
        "midi_kept": summarize(kept_infos),
        "rules": {"min_notes": MIN_NOTES, "min_seconds": MIN_SECONDS, "max_seconds": MAX_SECONDS,
                  "near_dup_shared_fraction": NEAR_DUP, "ngram": NGRAM, "max_df": MAX_DF,
                  "split_fractions": [0.90, 0.05, 0.05]},
        "splits": {"files": {s: counts.get(s, 0) for s in ("train", "validation", "test")}, "hours": hours,
                   "groups": len(set(final_groups.values())), "group_leaks": 0},
        "dropped_counts": dict(reasons),
        "dropped": dict(sorted(dropped.items())),
        "maestro_composer_artists": dict(composer_hits),
        "near_duplicates": near,
        "maestro_melody_matches": maestro_matches,
        "stopgrams": len(stop),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    inv_dir = ROOT / "data" / "inventory" / name
    man_dir = ROOT / "manifests" / name
    inv_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)
    with (inv_dir / "files.jsonl").open("w", encoding="utf-8") as f:
        for p, i in infos.items():
            e = by_path[p]
            f.write(json.dumps({**i.to_dict(), "artist": e.artist, "title": e.title,
                                "group": groups.get(p), "split": split.get(p)}, ensure_ascii=False) + "\n")
    (man_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (man_dir / "splits.json").write_text(json.dumps(
        {"dataset": name, "file_list_sha256": file_list_hash, "strict": dict(sorted(split.items()))},
        indent=1), encoding="utf-8")
    (man_dir / "license.json").write_text(json.dumps(LAKH.to_dict(), indent=2), encoding="utf-8")

    k = summary["midi_kept"]
    print(f"{name}: {len(entries)} files, kept {len(split)} ({k['total_hours']} h), groups {summary['splits']['groups']}")
    print(f"splits: {summary['splits']['files']}  hours: {hours}")
    print(f"dropped: {dict(reasons)}")
    print(f"near-duplicates across splits: {len(near)}  MAESTRO melody matches: {len(maestro_matches)}  "
          f"MAESTRO-composer artists: {dict(composer_hits)}")
    print(f"files with drums: {k['files_with_drums']}  programs used: {len(k['programs'])}  "
          f"time signatures (top): {dict(list(k['time_signatures'].items())[:5])}")
    print(f"elapsed {summary['elapsed_s']} s -> {man_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
