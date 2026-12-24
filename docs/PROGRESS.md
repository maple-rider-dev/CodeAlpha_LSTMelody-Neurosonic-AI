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

### M6 — Transformer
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
- About 0.53 s per optimizer step in BF16 training, ~124k tok/s, GPU 98–100%, 6.1 GB peak: an
  epoch takes about 3.1 min including validation, against 1.8 min for the LSTM.
- Precision check, 1 epoch (seed 1234): val loss **BF16 2.7578 vs FP32 2.7564**, 192 s vs 430 s.
  The gap (0.0014) is smaller than the LSTM's (0.009). BF16 adopted.

#### Full baseline run `transformer_baseline_20261224_175208`

| Epoch | Train loss | Val loss | LSTM val loss | Time |
|------:|-----------:|---------:|--------------:|-----:|
| 0 | 3.3312 | 2.7833 | 2.8377 | 194 s |
| 1 | 2.5612 | 2.4733 | 2.5544 | 193 s |
| 2 | 2.2777 | 2.3203 | 2.4345 | 186 s |
| 3 | 2.1177 | 2.2352 | 2.3774 | 186 s |
| 4 | 2.0082 | 2.1928 | 2.3415 | 186 s |
| 5 | 1.9286 | 2.1852 | 2.3193 | 186 s |
| 6 | 1.8683 | 2.1755 | 2.3047 | 185 s |
| **7** | **1.8162** | **2.1718** | 2.3021 | 184 s |
| 8 | 1.7741 | 2.1789 | 2.3005 | 185 s |
| 9 | 1.7373 | 2.1826 | 2.2945 | 184 s |
| 10 | 1.7015 | 2.1984 | 2.2886 | 183 s |
| 11 | 1.6720 | 2.2034 | 2.2877 | 186 s |
| 12 | 1.6464 | 2.2113 | 2.2934 | 185 s |

- **Stopped by early stopping after epoch 12**, exit code 0. Best checkpoint: epoch 7
  (step 2,560), val loss **2.1718**, 0.117 below the LSTM's best (2.2886, epoch 10). Passed the
  LSTM's best at epoch 3. About 40 min of training.
- It overfits sooner and harder than the LSTM: from epoch 8, val loss rises while train loss
  keeps falling, and the val–train gap reaches 0.56 at epoch 12 (LSTM: 0.45 at its last epoch).
  The next gains are more likely from regularisation or data (for example transposition
  augmentation) than from a bigger model.

#### Evaluation of the best checkpoint, against the LSTM
Report: `runs/transformer_baseline_20261224_175208/eval/eval_validation_20261224_183352.json`.
Same 48 validation prompts, sampling settings and seed as the LSTM evaluation (checked: the
prompt file lists are identical).

| Measure | Transformer | LSTM | Real continuation |
|---|---:|---:|---:|
| Validation loss (whole split) | **2.173** | 2.289 | — |
| Perplexity | **8.79** | 9.87 | — |
| Next-token accuracy | **34.8%** | 31.5% | — |
| Valid continuations | 95.8% | 97.9% | 95.8% |
| 4-gram repetition | **0.092** | 0.028 | 0.086 |
| 8-gram repetition | **0.030** | 0.008 | 0.027 |
| Pairwise pitch-class divergence (diversity) | 0.25 | 0.19 | 0.23 |
| Notes per second | 9.1 | 7.6 | 8.1 |
| Median note duration | 0.33 s | **0.45 s** | 0.43 s |
| Silence ratio | 0.32 | **0.25** | 0.26 |
| Pitch range (semitones) | 50.9 | 52.9 | 57.9 |
| Copied from train, mean / max fraction | 1.7% / 32.6% | 1.2% / 23.0% | 1.0% / 15.7% |
| Longest copied run (max) | 66 notes | 44 notes | 32 notes |
| Generation, 48 × 1,024 tokens batched | 11.0 s | 3.6 s | — |

Histogram overlap with the real continuations (1 = identical):

| | Pitch | Pitch class | Duration | Inter-onset | Velocity | Interval |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 0.89 | 0.94 | 0.80 | 0.88 | 0.90 | 0.93 |
| LSTM | 0.88 | 0.91 | 0.91 | 0.94 | 0.91 | 0.92 |

What this shows and does not show:
- **Better prediction:** lower loss and higher accuracy on the whole held-out split.
- **Repetition now matches real music.** The LSTM repeated itself about 3× less than real
  playing; the Transformer's 4- and 8-gram repetition is within about 10% of the real continuations.
  This is the clearest change, and it points to more motivic structure.
- **Rhythm got worse.** Notes are shorter (median 0.33 s vs 0.43 s real) and denser, with more
  silence; duration and inter-onset overlap fell from 0.91/0.94 to 0.80/0.88. The LSTM matched
  real timing more closely.
- **More copying than real music.** Mean copied fraction is 1.7% against 1.0% for real unseen
  music, and the longest match with a training file is 66 notes (real: 32). Consistent with its
  stronger overfitting; it needs listening and per-sample checks before use. The report does not
  yet say which continuation has the 66-note match.
- Generation is 3× slower than the LSTM in this batched setting (8 attention layers plus the
  cache recompute on overflow), but still about 4.5k tokens/s across the batch.
- None of this measures musical quality; that needs listening. The 6 saved pairs (prompt + model
  continuation, prompt + real continuation) are rendered to WAV in
  `outputs/transformer_baseline_samples/` (not tracked), next to `outputs/lstm_baseline_samples/`.

### M7 — Lakh MIDI, multi-instrument tokenizer, conditioning

#### Lakh MIDI v0.1, Clean MIDI subset
- Licence checked on the official page (https://colinraffel.com/projects/lmd/): CC BY 4.0; cite
  the page and Raffel's 2016 thesis (in `CITATION.cff`). The songs themselves are copyrighted, so
  commercial use is not marked as allowed. Only the Clean subset was downloaded (223 MB, approved),
  SHA-256 `DE1BB64C…F8C33DC5` recorded (no official checksum is published).
- Extracted as regular files only, renamed by content hash (the archive has Windows-invalid and
  over-long names); 17,257 MIDI files, 2,197 artists, no exact duplicates.
- `scripts/inventory_lakh.py` builds a split that cannot leak:
  - files grouped by song (artist + title with version suffixes such as ".1" removed, the same
    title across artists, identical content), and each group goes to one split by hash (90/5/5);
  - near-duplicates across splits removed by shared 12-note melody n-grams (>= 30% of a file's
    n-grams, the 389 most common n-grams ignored): 27 files dropped, mostly remixes and alternate
    versions of the same song;
  - 193 files whose artist matches a MAESTRO composer dropped (e.g. "Bach"), so classical
    arrangements cannot echo MAESTRO validation or test pieces; no Lakh melody matched a MAESTRO
    validation/test melody (a weak check: performances against scores);
  - 225 corrupt, 28 over 20 minutes and 1 too-short file dropped.
- Result: train 15,166 files (991 h), validation 823 (54.7 h), test 794 (52.9 h); 8,819 song
  groups, 0 group leaks. Manifests in `manifests/lakh-midi-v0.1/`.

#### Joint tokenizer and cache
- One miditok REMI tokenizer for both datasets: Program token per note, drums as their own
  pitch tokens, 32 tempo bins (40–250 qpm) and time signatures; 645 tokens.
- 33 control tokens put at the start of every piece: `style:maestro|lakh`, `composer:<name>`
  (MAESTRO only: the 12 composers with the most training files, the rest `composer:other`),
  `inst:<family>` for each of the 16 General MIDI families with notes, `inst:drums`, then
  `cond:end`. Vocabulary 678.
- The MAESTRO-only tokenizer and its cache id are unchanged (new options left out of the
  hashed config at their defaults; checked).
- Cache `data/processed/joint-maestro-lakh/ba40aa93341dd296`, 0 files failed:

| Split | MAESTRO files | Lakh files | MAESTRO tokens | Lakh tokens |
|---|---:|---:|---:|---:|
| train | 958 | 15,166 | 27.0M | 347.7M |
| validation | 135 | 823 | 3.0M | 18.3M |
| test | 177 | 794 | 3.5M | 18.0M |

#### Training support
- The control prefix is kept at the start of every training and validation window and its
  targets are ignored, so the model always sees its conditioning but is never trained to
  predict it. Validation windows tile each piece exactly once (tested).
- Pitch transposition: one shift per window, uniform in ±N semitones, limited so no note
  leaves the pitch range; drums and controls are never moved (tested, and checked on the
  joint cache).
- Source weights: files are drawn by length × weight. `maestro: 2.0` gives 11.9% MAESTRO
  windows in a 2,000-window check (13% expected from token counts).

#### Transposition ablation, MAESTRO only (`transformer_transpose5_20261224_200105`)
Config `configs/transformer_transpose5.yaml`: the M6 baseline with one change, each training
window shifted by a uniform -5..+5 semitones (validation not shifted). About 185 s per epoch;
early stopping after epoch 18, best at epoch 13.

| Epoch | Baseline val | Transposed val | Baseline train | Transposed train |
|---:|---:|---:|---:|---:|
| 2 | 2.320 | 2.316 | 2.278 | 2.341 |
| 4 | 2.193 | 2.146 | 2.008 | 2.076 |
| 7 (baseline best) | **2.172** | 2.056 | — | 1.917 |
| 13 (transposed best) | — | **2.008** | — | 1.758 |

Evaluation with the same 48 validation prompts, sampling settings and seed as M6 (report
`runs/transformer_transpose5_20261224_200105/eval/eval_validation_20261224_210649.json`; real
continuations in the last column):

| Measure | Transposed | Transformer (M6) | LSTM | Real |
|---|---:|---:|---:|---:|
| Validation loss | **2.009** | 2.173 | 2.289 | — |
| Next-token accuracy | **38.2%** | 34.8% | 31.5% | — |
| Valid continuations | 93.8% | 95.8% | 97.9% | 95.8% |
| 4-gram repetition | 0.103 | 0.092 | 0.028 | 0.086 |
| Notes per second | 8.2 | 9.1 | 7.6 | 8.1 |
| Silence ratio | 0.27 | 0.32 | 0.25 | 0.26 |
| Duration / inter-onset overlap | 0.88 / **0.97** | 0.80 / 0.88 | 0.91 / 0.94 | 1 |
| Pitch-class overlap | 0.93 | 0.94 | 0.91 | 1 |
| Best single-file match, max (mean) | 8.4% (0.8%) | 3.2% (0.4%) | 9.7% (0.3%) | 3.3% (0.2%) |
| Longest trill, max (samples > 32 notes) | 218 (2) | 65 (1) | 40 (1) | 25 (0) |

- **Transposition clearly helps prediction:** best validation loss 2.008 against 2.172, and it
  keeps improving for 6 more epochs before overfitting. Timing is also closer to real playing
  (inter-onset overlap 0.97, the best of the three models).
- **A new copy check.** The interval n-gram copy rate counts any pattern seen anywhere in training,
  so long trills look like copying. One transposed sample scored 86% "copied" with a 219-note run:
  it is a semitone trill on 6 pitches, and no single training file shares more than 3 of its
  36 distinct n-grams. `evaluate.py` now also reports the best **single-file match**,
  ignoring n-grams found in more than 20 training files. No model has a sample above 10%,
  so none reproduces a training piece.
- **Degeneration:** 2 of 48 transposed samples contain long trills (218 and 59 notes) against a
  real maximum of 25. This is a sampling problem to fix at generation time; it is not solved yet.
- Per-sample records (validity reasons, copy runs, longest trill, best training match) are now
  saved in every evaluation report.
- Conclusion: transposition stays on for the joint model.

#### Evaluation, API and UI
- `evaluate.py` keeps each file's prefix in its prompt, reports loss per source, takes
  `--source`, and adds a conditioning-adherence test. From each file's prefix alone it
  generates music, then compares the instrument families produced with those requested
  (precision, recall, exact match), by style. The baseline is the real opening of the same piece.
- API: `style`, `composer` and `instruments` for conditioned models, validated before the job is
  queued; unconditioned models reject them. With an upload, instruments default to the upload's.
  Control tokens can only appear in the prefix (never sampled), and each generation stores the
  controls it used.
- Studio shows a Conditioning panel only when the loaded model has control tokens. The piano roll
  colours up to three tracks (palette checked for colour-blind and normal-vision separation on
  the app's surface), folds the rest into "Other", draws drums as outlines and has a track legend.
  The preview synth plays drums as short noise hits instead of pitched tones.

### M8 — joint conditioned multi-instrument Transformer

#### Run `joint_transformer_20261224_210738`
Config `configs/joint_transformer.yaml`: the M6 architecture (d512, 8 layers, 25.6M parameters
with the 678-token vocabulary), 1,024-token context, transposition ±5, MAESTRO weight 2.0.
VRAM sweep (bf16, seq 1024): batch 16 = 3.3 GB / 112k tok/s, 32 = 6.2 GB / 113k tok/s,
64 = 12.0 GB / 114k tok/s; seq 2048 batch 32 = 12.0 GB / 96k tok/s. Batch 32 × 2.
- 30 epochs (the full schedule, no early stop), 389–413 s each, 3.31 h in total;
  112k tokens/s, 6.3 GB peak, GPU 99%.
- Best checkpoint: validation loss **0.9873** at epoch 27 (epochs counted from 0, as in the logs).
  Epoch 28 logged 0.9872, an improvement smaller than `min_delta` (0.001), so the checkpoint
  was not replaced. Last epoch: train 0.869, validation 0.988.
- These losses are not comparable with the MAESTRO-only models: this tokenizer adds a Program
  token before every note, which is easy to predict and lowers the average.

#### Evaluation, per source (32 validation prompts each, same sampling settings and seed)
Reports: `runs/joint_transformer_20261224_210738/eval/eval_validation_20261225_010624.json`
(MAESTRO) and `eval_validation_20261225_014902.json` (Lakh).

| Measure | MAESTRO model | MAESTRO real | Lakh model | Lakh real |
|---|---:|---:|---:|---:|
| Validation loss (source only) | 1.557 | — | 0.887 | — |
| Next-token accuracy | 50.8% | — | 73.0% | — |
| Valid continuations | 93.8% | 96.9% | 87.5% | 87.5% |
| Notes per second | 11.7 | 9.3 | 12.2 | 10.6 |
| Median note duration | 0.25 s | 0.36 s | 0.46 s | 0.42 s |
| 4-gram repetition | 0.090 | 0.087 | 0.202 | 0.136 |
| Duration / inter-onset overlap | 0.81 / 0.90 | 1 | 0.88 / 0.90 | 1 |
| Best single-file match, max | 8.6% | 4.6% | 8.0% | 12.9% |
| Longest copied run | 25 notes | 24 | 29 notes | 16 |
| Longest trill | 12 | 18 | 24 | 7 |

Conditioning adherence: generated from each file's control prefix alone, 1,024 new tokens,
compared with the real opening of the same piece (the same length):

| | Precision | Recall | Exact match | Drums present |
|---|---:|---:|---:|---:|
| Lakh, model | 98.6% | 69.3% | 18.8% | 96.9% |
| Lakh, real opening | 100% | 73.7% | 18.8% | 78.1% |
| MAESTRO, model | 100% | 100% | 100% | 0% |

- **The model follows the instrument request.** It almost never plays an instrument that was
  not asked for (precision 98.6%). Recall is 69%, close to the real openings' 74%: in about
  10 seconds of music not every instrument of the song has entered yet. MAESTRO prompts always
  give solo piano and no drums, as asked.
- **It overuses drums** (97% of Lakh samples against 78% of real openings) and repeats short
  patterns more than real Lakh music (4-gram repetition 0.20 against 0.14).
- **No reproduction of training pieces:** no sample shares more than 9% of its informative
  melody n-grams with any single training file.
- **No long trills** with the conditioned model (max 12 on MAESTRO, 24 on Lakh).
- MAESTRO continuations are denser, with shorter notes than real playing (0.25 s against 0.36 s
  median), as with the M6 Transformer.
- A live API check: the request `style=lakh`, `instruments=[piano, bass, drums]` produced exactly
  a piano track (program 0), an electric bass (program 33) and drums; it rendered to WAV.
- Generation of Lakh prompts was 675 tokens/s: prompts with different prefix lengths are
  generated as separate batches.

#### Fixes found while evaluating
- Batched generation needs equal-length prompts; conditioned prompts are grouped by length.
- The training n-gram index (16,124 files) took about 35 minutes single-threaded. It is now
  built in parallel and stored next to the cache (`eval_ngrams_n12.npz`); the Lakh evaluation
  then took 3.3 minutes in total.

### Trill limit at generation time (optional, off by default)
`SamplingConfig.max_alternation` with `pitch_of` (from `MiditokTokenizer.pitch_table()`, drums
excluded): once the pitch tokens of a sequence alternate between two pitches for that many tokens,
the one pitch that would extend the run is forbidden; everything else stays allowed. Tested: a
model that always continues a trill is capped, shorter trills and drum patterns are unchanged,
rows of a batch are independent, multi-instrument generation still decodes.

Choosing the limit from real music (longest two-pitch run in the pitch-token stream per piece):
MAESTRO train max 82, 99th percentile 50.9, 54 of 958 pieces above 32; MAESTRO validation max 51.
A limit of 32 would cut real trills, so **64** was used: above every validation piece and the
99th percentile of training pieces.

Re-measured on the transposed Transformer, same 48 validation prompts and seed (report
`runs/transformer_transpose5_20261224_200105/eval/eval_validation_20261225_021338.json`):

| Measure | Without limit | Limit 64 | Real |
|---|---:|---:|---:|
| Longest trill (melody notes) | 218 | **64** | 25 |
| Samples with a trill > 32 notes | 2 | 2 | 0 |
| Valid continuations | 93.75% | 93.75% | 95.83% |
| Overlap: pitch / pitch class | 0.891 / 0.929 | 0.891 / 0.930 | 1 |
| Overlap: duration / inter-onset | 0.878 / 0.967 | 0.881 / 0.963 | 1 |
| Best single-file match, max | 8.4% | 10.1% | 3.3% |
| Longest copied run | 219 | 140 | 32 |

- The limit caps the longest trill (218 → 64) without making validity or overlap worse, so it
  was kept, as an option (`--max-alternation 64` in `evaluate.py`); default generation is unchanged.
- It does not cure the degeneration: the capped sample moves on to another repetitive figure (its
  longest run of common melody n-grams is still 140 notes), and the 59-note trill is below the
  limit. Getting stuck in short repeated figures remains an open limitation of the MAESTRO-only
  Transformer.

### Tests
95 Python tests pass with the GPU visible (93 passed, 2 GPU-only skipped on CPU), including real
FluidSynth rendering, API end-to-end (also with a conditioned tokenizer), the Transformer
(causality, KV cache, training, exact resume), Lakh grouping and near-duplicates, and
conditioning prefixes and transposition. 9 frontend tests pass (`npm test`). CI runs the
Python tests on Ubuntu and Windows, and the frontend checks.

## Next
1. Listen to the saved sample pairs (`runs/*/eval/samples_validation_best/`); for the joint
   model, compare conditioned generations in the Studio.
2. The MAESTRO-only Transformer still gets stuck in short repeated figures; the optional trill
   limit caps trills but does not prevent this (see above). Try repetition-aware sampling or
   more data.
3. Reduce drum overuse and short-pattern repetition in Lakh-style generation (sampling
   settings first, then data weights).
4. Longer context for multi-track music (1,024 tokens is about 10 s); the sweep shows seq 2048
   fits at batch 32.
5. Visual review of the UI in a browser.
