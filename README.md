# NEUROSONIC AI

NEUROSONIC AI is a deep learning-powered music generation project that creates original piano compositions using neural networks. Built with PyTorch and the MAESTRO v3.0.0 dataset, it explores sequence modeling, music representation learning, and custom AI model training to generate expressive compositions.

An open-source research platform for **symbolic (MIDI) music generation**, built to train and run locally on a single consumer GPU (developed on an RTX 4060 Ti 16 GB, native Windows 11).

> **Status: milestones M0–M5 done.** A trained LSTM baseline, evaluation, generation with MIDI/WAV export, a FastAPI backend and a React studio UI. The Transformer (M6) is next. Everything below is measured and tested; see [docs/PROGRESS.md](docs/PROGRESS.md) for the full results.

## What exists
- **Data pipeline (M1):** MAESTRO v3.0.0 inventory (corrupt/empty/duplicate checks) and a *strict* composition-disjoint train/validation/test split. The official split puts 5 compositions in more than one split; the strict split removes those, with 0 leaks. Split manifests are in `manifests/`.
- **Tokenization:** REMI with 16 steps per beat (vocabulary of 347), sustain pedal folded into note durations, and a versioned on-disk token cache.
- **LSTM baseline + trainer (M2):** a 23.8M-parameter, 3-layer LSTM. The trainer supports BF16/FP16/FP32 mixed precision (each one measured on this GPU before use), warmup and cosine learning-rate schedule, exact resume, early stopping, TensorBoard and a GPU memory cap.
- **Evaluation (M3):** held-out loss, plus prompted continuations compared with the real continuation: note-statistic overlap, repetition, diversity, validity, and transposition-invariant detection of passages copied from the training set.
- **Generation and rendering:** sampling (temperature, top-k, top-p), MIDI post-processing, and WAV rendering through FluidSynth.
- **Backend (M4):** FastAPI on `127.0.0.1` for models, MIDI prompt uploads, generation jobs, history, audio and training metrics.
- **Frontend (M5):** a React + TypeScript studio with a dashboard, generation studio (piano roll, waveform, player), history, training charts and model management.

## Baseline result (LSTM, MAESTRO strict split)
Trained with BF16 for about 29 minutes; early stopping ended it after epoch 15, and the best checkpoint is from epoch 10.

| | Value |
|---|---|
| Validation loss / perplexity | 2.289 / 9.87 |
| Next-token accuracy (validation) | 31.5% |
| Note-statistic overlap with real continuations (pitch, duration, timing, velocity, interval) | 0.88–0.94 (1 = identical) |
| Training-set copying (mean fraction of notes) | 1.2% (real unseen music: 1.0%) |
| 4-note-pattern repetition | 0.028 (real music: 0.086) |

The note statistics are close to real playing, but the model repeats itself about 3× less than real music, which suggests continuations that wander, with little structure. These numbers do not measure musical quality; listening does. Details and caveats are in [docs/PROGRESS.md](docs/PROGRESS.md).

## Setup (Windows)
Requirements: [uv](https://docs.astral.sh/uv/), Node.js (for the UI), and an NVIDIA GPU (Blackwell needs the CUDA 12.8 PyTorch wheels, which `pyproject.toml` selects).

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[data,track,api,dev]"
.venv\Scripts\python.exe scripts\gpu_smoke_test.py   # what this GPU actually supports
.venv\Scripts\python.exe -m pytest
```

Optional, for WAV audio: install [FluidSynth](https://github.com/FluidSynth/fluidsynth/releases) and a General MIDI SoundFont (for example FluidR3_GM), then set `NEUROSONIC_FLUIDSYNTH_BIN` and `NEUROSONIC_SOUNDFONT` in `.env` (copy `.env.example`). [docs/SETUP.md](docs/SETUP.md) has the exact versions used.

## Usage
```powershell
# 1. Check the dataset and build the splits (MAESTRO in maestro-v3.0.0/)
.venv\Scripts\python.exe scripts\inventory_maestro.py
# 2. Tokenize into the cache (defaults: strict split, REMI, 16 steps per beat)
.venv\Scripts\python.exe scripts\preprocess_maestro.py
# 3. Train (override settings with --set train.batch_size=64;
#    resume with --resume runs\<run id>\checkpoints\last.pt)
.venv\Scripts\python.exe scripts\train.py --config configs\lstm_baseline.yaml
# 4. Evaluate a run against real continuations
.venv\Scripts\python.exe scripts\evaluate.py --run runs\<run id>
# 5. Backend, then the UI at http://localhost:5173
.venv\Scripts\python.exe scripts\serve.py
cd frontend; npm install; npm run dev
```

The token cache folder name is a hash of the tokenizer settings and file list, so the same data and settings rebuild to the same folder used in `configs/lstm_baseline.yaml`.

## Datasets
Datasets are **not** included and are never committed. MAESTRO v3.0.0 (MIDI) is expected at `maestro-v3.0.0/` in the repo root. MAESTRO is licensed **CC BY-NC-SA 4.0**, so any model weights trained on it inherit non-commercial, share-alike terms. Trained checkpoints are not published in this repository.

## Roadmap
~~M0 scaffold~~ → ~~M1 MAESTRO data pipeline~~ → ~~M2 LSTM baseline + trainer~~ → ~~M3 evaluation, generation, MIDI/WAV export~~ → ~~M4 FastAPI backend~~ → ~~M5 React studio UI~~ → **M6 Transformer** → M7 more datasets + conditioning → M8 multitrack, CI, docs.

## License
Code: MIT © maple-rider-dev. Datasets and trained weights keep their own licenses.
