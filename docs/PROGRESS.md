# Progress log

Measured results only. Hardware: RTX 5060 Ti 16 GB, Core Ultra 7 270K Plus, 32 GB RAM, Windows 11.

## 2026-12-24

### M0 — scaffold + GPU smoke test (committed `2151b56`)
`scripts/gpu_smoke_test.py`, torch 2.11.0+cu128, cuDNN 9.19:
- FP32 / FP16 / BF16 autocast training steps: finite, loss decreasing.
- SDPA: memory-efficient + cuDNN kernels OK (FP16, BF16); FlashAttention kernel not available.
- `torch.compile`: unavailable (no Triton). Pinned H2D 24.2 GB/s vs pageable 8.7 GB/s.
- Raw matmul TFLOPS varied ~35% between two runs (clock ramp); not used for decisions.

### M1 — MAESTRO v3.0.0 data pipeline
- Inventory (`scripts/inventory_maestro.py`): 1,276 files, all parse, 0 corrupt/empty/suspect,
  198.99 h, 7,040,163 notes, 0 exact / 0 note-content duplicates, pitch 21–108.
- **All files carry placeholder 120 qpm and 4/4** (performance captures): the beat grid is an
  absolute-time grid (beat = 0.5 s, "bar" = 2 s); tempo/time-signature tokens disabled.
- Splits: official has 5 compositions in more than one split. Strict (composition-disjoint, drops
  only): train 958 / val 135 / test 177 files; official test set preserved; 0 leaks (tested).
- Tokenizer comparison on 60 train files (`scripts/compare_tokenizers.py`): chose **REMI, 16
  steps/beat** (vocab 347, ~36.6 tokens/s of music, onset error mean 7.8 ms / p95 14.6 ms, 100% note
  retention, 0 token errors). Sustain pedal folded into note durations.
- Token cache `data/processed/maestro-v3.0.0/b21c97c6d674a04e`: train 21.04M, val 2.37M,
  test 2.75M tokens; rebuild is byte-identical.

### M2 — LSTM baseline + trainer
- VRAM sweep (23.8M-param LSTM, seq 512): BF16 batch 128 = 4.35 GB peak, ~234k tokens/s;
  FP32 batch 128 = 8.1 GB, ~132k tokens/s.
- Precision check, 1 epoch (320 steps, seed 1234): val loss **FP32 2.7917 vs BF16 2.8006**
  (single seed), 254 s vs 109 s. BF16 adopted; to be re-checked on the full run.
- GPU resume check: stop at step 60, resume to 120: schedule and loss continue. Exact resume is
  bit-verified on CPU in tests.
- Training telemetry: GPU util 94–97%, 171–174 W (180 W limit).

#### Full baseline run `lstm_baseline_20261224_151750`
Config `configs/lstm_baseline.yaml`: BF16, batch 128, seq 512, 320 steps/epoch (40,960 windows),
up to 30 epochs, early stopping patience 5. Validation = 2,000 fixed windows of the strict split.

| Epoch | Train loss | Val loss | Time |
|------:|-----------:|---------:|-----:|
| 0 | 3.4554 | 2.8377 | 107 s |
| 1 | 2.6360 | 2.5544 | 114 s |
| 2 | 2.4001 | 2.4345 | 108 s |
| 3 | 2.2731 | 2.3774 | 107 s |
| 4 | 2.1834 | 2.3415 | 106 s |
| 5 | 2.1195 | 2.3193 | 108 s |
| 6 | 2.0721 | 2.3047 | 107 s |
| 7 | 2.0306 | 2.3021 | 109 s |
| 8 | 1.9990 | 2.3005 | 116 s |
| 9 | 1.9705 | 2.2945 | 115 s |
| **10** | **1.9416** | **2.2886** | 114 s |
| 11 | 1.9188 | 2.2877 | 110 s |
| 12 | 1.8995 | 2.2934 | 109 s |
| 13 | 1.8779 | 2.2886 | 106 s |
| 14 | 1.8607 | 2.2962 | 106 s |
| 15 | 1.8408 | 2.2976 | 108 s |

- **Stopped by early stopping after epoch 15** (5 epochs without a val improvement ≥ 0.001; epoch
  11's −0.0009 is below that threshold). Exit code 0. Best checkpoint: epoch 10, step 3,520,
  val loss **2.2886** (perplexity ≈ 9.9). About 29 min of training at ~108 s/epoch.
- After epoch 10, train loss kept falling (1.94 → 1.84) while val loss rose slightly
  (2.29 → 2.30); the trainer flagged overfitting at epoch 15. More epochs at this size and
  dropout would not help; more regularisation or more data would.
- BF16 vs FP32 was compared only on 1 epoch (above); no full-length FP32 run has been done.

#### Evaluation of the best checkpoint (`scripts/evaluate.py`, validation split)
Report: `runs/lstm_baseline_20261224_151750/eval/eval_validation_20261224_154824.json`.
48 prompts of 256 tokens, one per validation file, cut at a bar about one third into the file;
the model continues each for 1,024 tokens (temperature 1.0, top-p 0.95, seed 1234), and the real
continuation of the same length is the reference. Copy detection uses 12-note melodic-interval
n-grams from the training split.

- Whole validation split: loss 2.2894, perplexity 9.87, next-token accuracy 31.5%
  (2,372,691 tokens, 4,706 windows).
- Generation: 48 × 1,024 tokens batched in 3.6 s on the GPU (13.5k tokens/s in total). This is
  batched throughput, not the latency of a single request.

| Measure | Model | Real continuation |
|---|---:|---:|
| Valid continuations | 97.9% (47/48) | 95.8% (46/48) |
| Invalid-token rate | 0.026% | 0% |
| Notes per continuation | 268 | 274 |
| Duration | 46.0 s | 41.2 s |
| Notes per second | 7.6 | 8.1 |
| Pitch range (semitones) | 52.9 | 57.9 |
| Mean polyphony / max | 4.5 / 12.8 | 5.5 / 16.5 |
| 4-gram repetition | 0.028 | 0.086 |
| 8-gram repetition | 0.008 | 0.027 |
| Pairwise pitch-class divergence (diversity) | 0.19 | 0.23 |
| Copied from train, mean / max fraction | 1.2% / 23.0% | 1.0% / 15.7% |
| Longest copied run (max) | 44 notes | 32 notes |

Histogram overlap with the real continuations (1 = identical): pitch 0.88, pitch class 0.91,
duration 0.91, inter-onset interval 0.94, velocity 0.91, melodic interval 0.92.
(The 1-epoch checkpoint scored 0.62–0.85 on 6 prompts, CPU test of the script.)

What this shows and does not show:
- Note statistics are close to real MAESTRO continuations, and copying from the training set
  is at the level the real, unseen validation music itself shows (presumably common figures such
  as scales and arpeggios; not checked).
  One continuation has a 44-note match with a training file; the report does not yet say
  which, so it cannot be checked by ear yet.
- The model repeats itself about **3× less** than real music (4- and 8-gram repetition), and
  plays with less polyphony and a narrower range. That points to meandering continuations with
  little motivic repetition or structure. These statistics cannot judge phrasing, harmony or
  long-range form; that needs listening.
- The validity check also fails 2 of the 48 *real* continuations, so it is measuring something
  real pedalled piano can do. The likely cause is the polyphony limit of 24 notes, since pitch,
  velocity and duration are always in range after decoding. This is not confirmed: only 6
  samples per side are saved, and all 6 pass.

### M3 / M4 — evaluation, generation, rendering, API
- Metrics module (validity, distribution overlap vs reference, repetition, diversity,
  transposition-invariant copy detection) unit-tested and run on the trained baseline (see M2).
- End-to-end on the 1-epoch BF16 checkpoint: API load → generate 2×1024 tokens → MIDI + FluidSynth
  WAV → download all succeeded. Generation took 14.3 s (slow; to profile). The output is from a
  1-epoch model and says nothing about musical quality.

### M5 — frontend
- React 19 + TypeScript 7.1 + Vite 8: type check clean, 6 unit tests pass, production build OK.
- Verified through the Vite proxy against the running backend (health, models, generations,
  run metrics, WAV download). **Not visually inspected yet**: no browser in this session.

### M6 — Transformer (in progress)
- `src/neurosonic/models/transformer.py`: decoder-only, pre-LayerNorm, rotary position
  embeddings, GELU MLP, tied embeddings, attention through PyTorch SDPA. The baseline config
  (`configs/transformer_baseline.yaml`, d_model 512, 8 layers, 8 heads) has **25.4M** parameters
  (LSTM: 23.8M) and uses the same data, split, sequence length (512) and tokens per epoch.
- Generation uses a KV cache. When the cache would exceed the training window, it keeps the
  most recent half and recomputes it from position 0, so every prediction is computed exactly
  as in training. Tests check that cached and uncached logits match, including after an overflow.
- VRAM sweep (`runs/benchmarks/vram_sweep_transformer_20261224_173928.json`, seq 512):
  BF16 batch 64 = 6.0 GB, ~106k tok/s; batch 128 = 11.7 GB, ~108k tok/s; batch 256 OOM.
  FP32 batch 64 = 10.3 GB, ~54k tok/s; batch 128 OOM. Seq 1024: BF16 batch 64 = 11.7 GB.
  The config uses batch 64 × 2 accumulation steps (the LSTM's effective batch of 128).
- Attention kernels at this shape (BF16, fwd+bwd): cuDNN 4.2 ms, memory-efficient 5.0 ms,
  math 37.1 ms. Attention is a small part of a step; the memory is ordinary activation storage.
- Applying the rotary embedding in BF16 instead of FP32: 15% faster steps (125k vs 108k tok/s),
  same peak memory. Adopted.
- About 0.53 s per optimizer step in BF16 training, ~124k tok/s, GPU 98%: an epoch takes about
  2.8 min, against 1.8 min for the LSTM.

### Tests
75 Python tests pass (`pytest`, on CPU), including real FluidSynth rendering, API end-to-end, and
the Transformer (causality, KV cache, training, exact resume). 6 frontend tests pass (`npm test`).

## Next
1. Listen to the 6 saved sample pairs (`runs/lstm_baseline_20261224_151750/eval/samples_validation_best/`).
2. Record per-sample results in the evaluation report (validity reasons, copied runs), so the
   2 failing real continuations and the 44-note training match can be found and checked.
3. Visual review of the UI in a browser.
4. Profile generation speed.
