# Contributing

Thanks for your interest in NEUROSONIC AI. This is a research codebase: changes are welcome when they
come with evidence that they work.

## Setup

See the README for the full setup. In short (Windows, PowerShell):

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[data,track,api,dev]"
cd frontend; npm install
```

## Before you open a pull request

```powershell
.venv\Scripts\python.exe -m ruff check src tests scripts
.venv\Scripts\python.exe -m pytest
cd frontend; npm run typecheck; npm test; npm run build
```

CI runs the same checks on Linux and Windows with CPU-only PyTorch. Tests that need MAESTRO,
FluidSynth or a GPU skip themselves when those are missing, so run them locally if you change that
code.

## Rules

- **Never commit data or artifacts:** datasets, MIDI or audio files (except the small generated test
  fixtures), checkpoints, run folders, `.env` files or tool binaries. `.gitignore` covers these, so
  don't force-add around it.
- **Measure, don't assume.** Batch sizes, precision choices and performance claims need a measurement
  (`scripts/gpu_smoke_test.py`, `scripts/vram_sweep.py`, a training run), with the result recorded
  next to the setting or in `docs/PROGRESS.md`.
- **Keep the splits clean.** Train, validation and test stay separate. A new dataset needs a leakage
  check against the existing splits (same composition or song, and identical content) before it is
  used for training.
- **Respect dataset licenses.** Record each dataset's license in `src/neurosonic/data/licenses.py`
  from its official source. Models trained on MAESTRO inherit CC BY-NC-SA 4.0: non-commercial,
  share-alike; this includes the joint MAESTRO + Lakh model. Lakh MIDI is CC BY 4.0 (cite the page
  and Raffel's thesis), but its songs are copyrighted, so treat models trained on it as research-only.
- **Loss is not quality.** A model change should report the evaluation (`scripts/evaluate.py`) against
  the real continuations, not only the validation loss.
- **Keep inference separate from training.** `src/neurosonic/inference` and the API must not import
  the training loop's internals beyond model construction.

## Adding a model

1. Implement it in `src/neurosonic/models/` with `forward(x) -> logits`, plus either a returned state
   or a `new_cache(window)` method for fast generation.
2. Register it in `MODEL_REGISTRY` in `src/neurosonic/training/trainer.py`.
3. Add tests (causality, cached vs uncached generation, a short training run, exact resume), a config
   in `configs/`, a VRAM sweep, and an evaluation against the existing baselines.

## Commits

Use short imperative messages that say what changed and why. One logical change per commit.
