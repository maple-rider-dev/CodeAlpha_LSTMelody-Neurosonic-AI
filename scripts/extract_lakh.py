"""M7: extract the Lakh MIDI Clean subset (clean_midi.tar.gz) safely.

The archive has file names that are invalid or too long on Windows, so files are stored by content
hash instead: ``<dst>/files/<sha[:2]>/<sha>.mid``. The original archive paths
("clean_midi/<artist>/<title>.mid") go in ``<dst>/extract_manifest.jsonl``; identical files are stored
once and list every original path. Only regular files at that exact depth are extracted (no links,
absolute paths or ".."), and an existing extraction is never overwritten.

Download the archive yourself from https://colinraffel.com/projects/lmd/ (CC BY 4.0), then:

  .venv\\Scripts\\python.exe -I scripts\\extract_lakh.py <path\\to\\clean_midi.tar.gz> datasets\\lakh-midi-v0.1
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tarfile
import time


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    manifest = dst / "extract_manifest.jsonl"
    if manifest.exists() or (dst / "files").exists():
        print(f"refusing to overwrite an existing extraction in {dst}")
        return 1
    files = dst / "files"
    t0 = time.time()
    by_sha: dict[str, dict] = {}
    skipped: dict[str, int] = {}
    with tarfile.open(src, "r:gz") as tf:
        for m in tf:
            if m.isdir():
                continue
            if not m.isfile():
                skipped["non-file"] = skipped.get("non-file", 0) + 1
                continue
            parts = pathlib.PurePosixPath(m.name).parts
            if m.name.startswith(("/", "\\")) or ".." in parts or len(parts) != 3 or parts[0] != "clean_midi":
                skipped["unexpected-path"] = skipped.get("unexpected-path", 0) + 1
                continue
            data = tf.extractfile(m).read()
            sha = hashlib.sha256(data).hexdigest()
            if sha not in by_sha:
                out = files / sha[:2] / f"{sha}.mid"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
                by_sha[sha] = {"sha256": sha, "path": out.relative_to(dst).as_posix(), "bytes": len(data),
                               "originals": []}
            by_sha[sha]["originals"].append({"artist": parts[1], "title": pathlib.PurePosixPath(parts[2]).stem,
                                             "archive_path": m.name})
    rows = list(by_sha.values())
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    n_orig = sum(len(r["originals"]) for r in rows)
    artists = {o["artist"] for r in rows for o in r["originals"]}
    print(f"archive files {n_orig}  unique contents {len(rows)}  exact duplicates {n_orig - len(rows)}  "
          f"artists {len(artists)}  skipped {skipped}  {sum(r['bytes'] for r in rows) / 2**20:.0f} MiB  "
          f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
