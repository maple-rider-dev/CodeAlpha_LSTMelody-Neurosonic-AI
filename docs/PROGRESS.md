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

### M2 — LSTM baseline + trainer (not yet trained to convergence)
- VRAM sweep (23.8M-param LSTM, seq 512): BF16 batch 128 = 4.35 GB peak, ~234k tokens/s;
  FP32 batch 128 = 8.1 GB, ~132k tokens/s.
- Precision check, 1 epoch (320 steps, seed 1234): val loss **FP32 2.7917 vs BF16 2.8006**
  (single seed), 254 s vs 109 s. BF16 adopted; to be re-checked on the full run.
- GPU resume check: stop at step 60, resume to 120: schedule and loss continue. Exact resume is
  bit-verified on CPU in tests.
- Training telemetry: GPU util 94–97%, 171–174 W (180 W limit).

#### Full baseline run `lstm_baseline_20261224_151750` (in progress)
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

Validation loss is still improving but by less each epoch (−0.12, −0.06, −0.04, −0.02), and the
validation–train gap has grown from −0.08 at epoch 1 to +0.20 at epoch 5. Final results and the
evaluation report will be added when the run ends.

### M3 / M4 — evaluation, generation, rendering, API
- Metrics module (validity, distribution overlap vs reference, repetition, diversity,
  transposition-invariant copy detection) unit-tested; **not yet run on a trained model**.
- End-to-end on the 1-epoch BF16 checkpoint: API load → generate 2×1024 tokens → MIDI + FluidSynth
  WAV → download all succeeded. Generation took 14.3 s (slow; to profile). The output is from a
  1-epoch model and says nothing about musical quality.

### M5 — frontend
- React 19 + TypeScript 7.1 + Vite 8: type check clean, 6 unit tests pass, production build OK.
- Verified through the Vite proxy against the running backend (health, models, generations,
  run metrics, WAV download). **Not visually inspected yet**: no browser in this session.

### Tests
64 Python tests pass (`pytest`), including real FluidSynth rendering and API end-to-end on CPU.

## Next
1. Finish the full LSTM training run (in progress, see M2).
2. Run `scripts/evaluate.py` (committed `219b44d`) on the trained model's best checkpoint.
3. Visual review of the UI in a browser.
4. Profile generation speed.
