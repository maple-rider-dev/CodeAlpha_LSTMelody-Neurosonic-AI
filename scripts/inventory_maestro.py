"""M1: validate MAESTRO, extract per-file metadata, detect duplicates, build leakage-aware splits.

Read-only with respect to the dataset. Writes:
  data/inventory/maestro-v3.0.0/files.jsonl      per-file metadata (gitignored)
  manifests/maestro-v3.0.0/summary.json          dataset summary            (tracked)
  manifests/maestro-v3.0.0/splits.json           official + strict splits   (tracked)
  manifests/maestro-v3.0.0/license.json          license / attribution      (tracked)

Usage:  .venv\\Scripts\\python.exe scripts\\inventory_maestro.py [--root maestro-v3.0.0] [--workers N]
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

from neurosonic.data.inventory import analyze_midi, find_duplicates, summarize  # noqa: E402
from neurosonic.data.licenses import MAESTRO  # noqa: E402
from neurosonic.data.maestro import build_splits, load_metadata, reconcile_files  # noqa: E402
from neurosonic.data.splits import check_disjoint  # noqa: E402


def _analyze(args: tuple[str, str]):
    full, rel = args
    return analyze_midi(full, rel)


def _split_counts(assign: dict[str, str]) -> dict[str, int]:
    c = Counter(assign.values())
    return {s: c.get(s, 0) for s in ("train", "validation", "test")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("NEUROSONIC_MAESTRO_DIR", "maestro-v3.0.0"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    root = (ROOT / args.root).resolve() if not Path(args.root).is_absolute() else Path(args.root)
    name = root.name
    t0 = time.perf_counter()

    entries = load_metadata(root)
    rec = reconcile_files(root, entries)
    if rec["missing"]:
        print(f"ERROR: {len(rec['missing'])} files listed in metadata are missing, e.g. {rec['missing'][:3]}")
        return 1

    jobs = [(str(root / e.midi), e.midi) for e in entries]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        infos = list(ex.map(_analyze, jobs, chunksize=16))
    by_path = {i.path: i for i in infos}

    dups = find_duplicates(infos)
    splits = build_splits(entries)
    official = splits["official"]

    # Content duplicates that straddle splits are leakage even if titles differ.
    cross_split_content = [g for g in dups["content"] if len({official[p] for p in g}) > 1]
    priority = {"test": 0, "validation": 1, "train": 2}
    for g in cross_split_content:
        winner = min((official[p] for p in g), key=priority.__getitem__)
        for p in g:
            if official[p] != winner and p in splits["strict"]:
                del splits["strict"][p]
                splits["strict_dropped"][p] = f"identical note content also in {winner}"

    # Exclude unusable files from both schemes (recorded, never silently).
    unusable = {i.path: i.status for i in infos if i.status in ("corrupt", "empty")}
    for scheme in ("official", "strict"):
        for p in unusable:
            splits[scheme].pop(p, None)

    groups = {e.midi: e.group for e in entries}
    leaks_strict = check_disjoint(splits["strict"], groups)
    if leaks_strict:
        print(f"ERROR: strict split leaks compositions: {leaks_strict[:5]}")
        return 1

    hours = {
        scheme: {s: round(sum(by_path[p].duration_s or 0 for p, sp in splits[scheme].items() if sp == s) / 3600, 2)
                 for s in ("train", "validation", "test")}
        for scheme in ("official", "strict")
    }
    file_list_hash = hashlib.sha256(
        "\n".join(f"{i.path}:{i.sha256}" for i in sorted(infos, key=lambda x: x.path)).encode()
    ).hexdigest()

    summary = {
        "dataset": name,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "file_list_sha256": file_list_hash,
        "metadata_rows": len(entries),
        "unlisted_files_on_disk": rec["unlisted"],
        "midi": summarize(infos),
        "unusable_files": unusable,
        "suspect_files": {i.path: i.reasons for i in infos if i.status == "suspect"},
        "duplicates": {
            "exact_groups": dups["exact"],
            "content_groups": dups["content"],
            "content_groups_across_splits": cross_split_content,
        },
        "splits": {
            "official": {"files": _split_counts(splits["official"]), "hours": hours["official"],
                         "composition_leaks": len(check_disjoint(splits["official"], groups))},
            "strict": {"files": _split_counts(splits["strict"]), "hours": hours["strict"],
                       "composition_leaks": 0, "dropped": splits["strict_dropped"]},
            "conflicting_compositions": splits["conflicting_groups"],
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    inv_dir = ROOT / "data" / "inventory" / name
    man_dir = ROOT / "manifests" / name
    inv_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)
    with (inv_dir / "files.jsonl").open("w", encoding="utf-8") as f:
        for i in infos:
            f.write(json.dumps(i.to_dict()) + "\n")
    (man_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (man_dir / "splits.json").write_text(json.dumps({
        "dataset": name,
        "file_list_sha256": file_list_hash,
        "official": dict(sorted(splits["official"].items())),
        "strict": dict(sorted(splits["strict"].items())),
    }, indent=1), encoding="utf-8")
    (man_dir / "license.json").write_text(json.dumps(MAESTRO.to_dict(), indent=2), encoding="utf-8")

    s = summary["midi"]
    print(f"{name}: {s['files']} files, status={s['status']}, {s['total_hours']} h, {s['total_notes']:,} notes")
    print(f"exact dup groups={len(dups['exact'])}  content dup groups={len(dups['content'])}  "
          f"content dups across splits={len(cross_split_content)}")
    for scheme in ("official", "strict"):
        sp = summary["splits"][scheme]
        print(f"{scheme:8s} files={sp['files']} hours={sp['hours']} composition_leaks={sp['composition_leaks']}")
    print(f"time signatures: {s['time_signatures']}")
    print(f"tempo(first) qpm: {s['tempo_qpm_first']}  pitch range: {s['pitch_min']}-{s['pitch_max']}  "
          f"max polyphony: {s['max_polyphony']}")
    print(f"suspect reasons: {s['suspect_reasons']}")
    print(f"elapsed {summary['elapsed_s']} s -> {man_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
