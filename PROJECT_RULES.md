# Project rules — NEUROSONIC AI

Research platform for symbolic (MIDI) music generation, trained locally on one RTX 5060 Ti 16 GB.

## Rules
- **Git attribution:** never add co-author trailers, tool-generated footers, or credit to any assistant or tool in commits, PRs or docs. The author is `maple-rider-dev` (repo-local git config uses `88433131+maple-rider-dev@users.noreply.github.com`; never commit with another identity).
- Never commit datasets, audio, checkpoints, `.env` or run outputs (see `.gitignore`).
- `maestro-v3.0.0/` stays at the repo root as user data: read it, never move, modify or delete it.
- Ask before large installs, dataset downloads, system changes or destructive operations.
- Never hardcode batch sizes or claim GPU/precision support without a measured result (`scripts/gpu_smoke_test.py`, VRAM sweeps).
- Never report a test or feature as working without running it.
- Keep train/validation/test separate; any new dataset needs a leakage check against existing splits.

## Environment
- Native Windows 11, PowerShell. Python 3.12 venv at `.venv`, managed with `uv`
  (`uv.exe` is in the Python 3.10 user Scripts folder, not on PATH).
- PyTorch comes from the CUDA 12.8 index configured in `pyproject.toml` (Blackwell needs cu128+).
- Run tools with `.venv\Scripts\python.exe`.

## Commands
- GPU smoke test: `.venv\Scripts\python.exe scripts\gpu_smoke_test.py`
- Tests: `.venv\Scripts\python.exe -m pytest`

## Layout (details in docs/ARCHITECTURE.md)
`src/neurosonic/` (data, tokenization, models, training, eval, inference, render, api), `frontend/`
(Vite + React + TS), `configs/`, `scripts/`, `tests/`, `docs/`, `.github/workflows/` (CI).
Gitignored: `data/`, `datasets/`, `runs/`, `checkpoints/`, `outputs/`, `tools/`.
- Lint: `.venv\Scripts\python.exe -m ruff check src tests scripts` (rules pinned in `pyproject.toml`).
- In PowerShell, `$env:CUDA_VISIBLE_DEVICES=""` *removes* the variable; to test without the GPU, set it
  from bash (`CUDA_VISIBLE_DEVICES="" ...`).

## Milestones
M0 scaffold + GPU smoke test → M1 MAESTRO pipeline → M2 LSTM + trainer → M3 eval/generation/render →
M4 backend → M5 frontend → M6 Transformer → M7 more datasets + conditioning → M8 multitrack, CI, docs.
