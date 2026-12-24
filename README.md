# NEUROSONIC AI

NEUROSONIC AI is a deep learning-powered music generation project that creates original piano compositions using neural networks. Built with PyTorch and the MAESTRO v3.0.0 dataset, it explores sequence modeling, music representation learning, and custom AI model training to generate expressive compositions.

An open-source research platform for **symbolic (MIDI) music generation**, built to train and run locally on a single consumer GPU (developed on an RTX 5060 Ti 16 GB, native Windows 11).

> **Status: milestone M0 (scaffold + GPU smoke test).** There are no trained models yet. This README only describes what exists and is tested.

## What exists today
- Project packaging (`pyproject.toml`) with PyTorch pinned to the CUDA 12.8 wheel index (required for NVIDIA Blackwell GPUs, compute capability 12.0).
- `scripts/gpu_smoke_test.py`: measures, instead of assuming, what the local GPU supports: FP32/TF32/FP16/BF16 matmul accuracy and throughput, AMP training steps, attention (SDPA) backends, `torch.compile`, and pinned-memory transfer speed. Results are saved as JSON under `runs/benchmarks/`.
- Unit tests in `tests/`.

## Setup (Windows)
```powershell
# Requires uv (https://docs.astral.sh/uv/)
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe scripts\gpu_smoke_test.py
.venv\Scripts\python.exe -m pytest
```

## Datasets
Datasets are **not** included and are never committed. MAESTRO v3.0.0 (MIDI) is expected at `maestro-v3.0.0/` in the repo root. MAESTRO is licensed **CC BY-NC-SA 4.0**, so any model weights trained on it inherit non-commercial, share-alike terms.

## Roadmap
M0 scaffold → M1 MAESTRO data pipeline → M2 LSTM baseline + trainer → M3 evaluation, generation, MIDI/WAV export → M4 FastAPI backend → M5 React studio UI → M6 Transformer → M7 more datasets + conditioning → M8 multitrack, CI, docs.

## License
Code: MIT © maple-rider-dev. Datasets and trained weights keep their own licenses.
