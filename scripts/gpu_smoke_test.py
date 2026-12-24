"""M0 GPU smoke test: measures what this machine actually supports and saves a JSON report.

Usage:  .venv\\Scripts\\python.exe scripts\\gpu_smoke_test.py [--out runs/benchmarks]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurosonic.hardware import run_all  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "benchmarks"))
    args = ap.parse_args()

    report = run_all()
    report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gpu_smoke_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {path}")
    return 0 if report["environment"].get("cuda_available") else 1


if __name__ == "__main__":
    raise SystemExit(main())
