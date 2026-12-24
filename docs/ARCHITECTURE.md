# Architecture

NEUROSONIC AI turns MIDI datasets into token sequences, trains language models on them, and generates
new music through a local API and web studio. Every stage writes versioned files that the next stage
reads. Training, inference and the UI are separate processes, so a long training run never blocks
generation.

```
datasets (MIDI, read-only)
   │  scripts/inventory_*.py      validation, duplicates, leakage-safe splits → manifests/
   ▼
manifests/<dataset>/splits.json
   │  scripts/preprocess_*.py     tokenizer (+ control prefix) → versioned token cache
   ▼
data/processed/<dataset>/<cache_id>/   <split>.tokens.npy + <split>.index.json, tokenizer, cache.json
   │  scripts/train.py            Trainer: AMP, accumulation, resume, early stopping
   ▼
runs/<name>_<timestamp>/          config, metrics.jsonl, checkpoints/{best,last}.pt
   │  scripts/evaluate.py         held-out loss + prompted continuations vs real music
   │  scripts/serve.py            FastAPI: load model → generate → MIDI → WAV
   ▼
frontend/ (React)                 studio, history, training charts, model management
```

## Package layout (`src/neurosonic/`)

| Module | Responsibility |
|---|---|
| `data/` | Dataset readers (`maestro.py`, `lakh.py`), MIDI inventory (`inventory.py`), split construction and leakage checks (`splits.py`), melody near-duplicate detection (`neardup.py`), license records (`licenses.py`). |
| `tokenization/` | `MusicTokenizer` protocol and registry (`base.py`), the miditok-backed REMI/TSD tokenizer with optional programs, tempos and control tokens (`miditok_tok.py`), the conditioning vocabulary (`conditioning.py`), and the token cache (`cache.py`). |
| `models/` | `lstm.py` (stacked single-layer LSTMs) and `transformer.py` (decoder with RoPE and a KV cache). |
| `training/` | Strict YAML configs (`config.py`), window datasets (`dataset.py`), the `Trainer` (`trainer.py`), GPU telemetry (`telemetry.py`). |
| `inference/` | Autoregressive sampling (`sampling.py`) and checkpoint loading (`loader.py`). Imports nothing from the API. |
| `eval/` | Tokenizer-independent note metrics: validity, distribution overlap, repetition, diversity, copy detection. |
| `midi_io.py`, `render/` | MIDI post-processing (transpose, tempo, truncation) and WAV rendering through FluidSynth. |
| `api/` | FastAPI app, request schemas, and `InferenceService` (one GPU worker thread, job queue, history). |
| `hardware.py`, `cuda.py` | Measured GPU capability probes; the single "is a CUDA device usable" check. |

## Key decisions

**Splits are leakage-safe by construction.** MAESTRO's official split puts 5 compositions in more
than one split. The *strict* split removes files (never moves them) with priority test > validation >
train, keyed by a normalised composer + title, and the inventory also drops cross-split content
duplicates. Any new dataset is checked against the existing splits before use.

**The token cache is content-addressed.** `cache_id` is a hash of the tokenizer config, the file list,
the split scheme and a format version, so changing any of them makes a new cache instead of silently
reusing a stale one. Tokens are a flat `uint16` array per split plus an index of offsets, memory-mapped
by the data loaders.

**Conditioning is a token prefix.** A conditioned sequence is `[BOS, style, (composer), instrument
families..., cond:end, music..., EOS]`. Control tokens sit after the base vocabulary, so a
tokenizer without them is unchanged, and their names are validated so a typo cannot train silently.
The cache records each file's prefix length; training and validation windows always start with the
prefix and ignore its targets. At generation time controls are forbidden after the prefix, and the
API builds and validates the prefix (`conditioning.build_controls`) before queueing a job.

**Multiple datasets share one cache, not one split.** Each dataset keeps its own leakage-safe split;
the joint cache prefixes file ids with the source (`maestro:`, `lakh:`), training draws files by
length × per-source weight, and evaluation reports loss and samples per source. Lakh songs are
grouped (title variants, the same title across artists, identical content) before hashing to a
split, and files sharing too many informative melody n-grams across splits are removed.

**Models share one interface.** `forward(x)` returns logits for training. For generation, a model
either returns `(logits, state)` (the LSTM) or offers `new_cache(window)` (the Transformer). The
sampler uses whichever exists, so adding a model means registering it in `MODEL_REGISTRY`.

**The Transformer's KV cache matches training.** Training windows start at position 0 and hold at most
`seq_len` tokens. When generation would overflow the window, the cache keeps the most recent half and
recomputes it from position 0, so every prediction sees context computed exactly as in training. Tests
check that cached logits equal a full forward pass over the same tokens.

**Resume is exact.** Checkpoints store model, optimizer, scheduler, scaler, every RNG state and the
position inside the epoch. Data loaders use explicit generators, so a resumed run produces the same
weights as an uninterrupted one (bit-exact on CPU in tests).

**Claims are measured.** Batch sizes, precision and kernels come from `scripts/gpu_smoke_test.py` and
`scripts/vram_sweep.py` on the actual GPU, and the reasons are recorded in the configs and in
`docs/PROGRESS.md`.

## Platform notes (Windows 11, RTX 5060 Ti, torch 2.11 + CUDA 12.8)

- WDDM silently spills VRAM into system RAM instead of raising out-of-memory, which made one step 40×
  slower. The trainer and sweep cap the allocator with `set_per_process_memory_fraction`.
- `nn.LSTM(num_layers>1, dropout>0)` in training mode crashes the process at exit (cuDNN 9.19). The
  LSTM is built from single-layer modules with explicit dropout instead.
- No Triton, so `torch.compile` is unavailable. FlashAttention is unavailable; the cuDNN and
  memory-efficient SDPA kernels work.
- With `CUDA_VISIBLE_DEVICES=""`, torch reports CUDA available with 0 devices; `cuda_usable()` checks
  both.

## Backend and frontend

`scripts/serve.py` binds to `127.0.0.1` only. `InferenceService` holds at most one loaded model and
runs generation and rendering on a single worker thread, so requests never compete for the GPU. Upload
size, token counts and sample counts are bounded, and every ID in a path is validated against a
pattern before it touches the file system. The frontend calls the API through the Vite proxy
(`/api` → `127.0.0.1:8000`); it plays rendered WAVs, or previews MIDI with a Web Audio synth when
FluidSynth is absent. The Studio shows conditioning controls only when the loaded model's tokenizer has
them (`controls` in the model info). Multi-track pieces are drawn per track (three colour-blind-safe
hues, then "Other", drums as outlines).
