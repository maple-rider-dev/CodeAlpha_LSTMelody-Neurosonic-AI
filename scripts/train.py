"""Train a model from a YAML config, or resume a run.

  .venv\\Scripts\\python.exe scripts\\train.py --config configs\\lstm_baseline.yaml
  .venv\\Scripts\\python.exe scripts\\train.py --resume runs\\<run>\\checkpoints\\last.pt
  .venv\\Scripts\\python.exe scripts\\train.py --config ... --max-steps 200     # short smoke run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from neurosonic.training.config import from_dict  # noqa: E402
from neurosonic.training.trainer import Trainer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config")
    g.add_argument("--resume")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set train.precision=bf16 --set name=x")
    args = ap.parse_args()

    cfg = None
    if args.config:
        raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        for item in args.set:
            key, _, value = item.partition("=")
            node = raw
            *parents, leaf = key.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = yaml.safe_load(value)
        cfg = from_dict(raw)
    elif args.set:
        ap.error("--set cannot be used with --resume (a resumed run keeps its saved config)")
    trainer = Trainer(cfg, resume=args.resume, device=args.device, max_steps=args.max_steps)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"run dir: {trainer.run_dir}\nparameters: {n_params:,}  vocab: {trainer.vocab_size}  "
          f"steps/epoch: {trainer.steps_per_epoch}  precision: {trainer.cfg.train.precision}")
    result = trainer.fit()
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
