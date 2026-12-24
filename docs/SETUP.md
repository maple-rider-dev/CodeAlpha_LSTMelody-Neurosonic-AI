# Setup (Windows 11, native)

## Python environment
```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[data,track,api,dev]"
```
PyTorch comes from the CUDA 12.8 wheel index configured in `pyproject.toml`; Blackwell GPUs
(compute capability 12.0) need cu128 or newer. Verified: `torch 2.11.0+cu128`, arch list includes `sm_120`.

Pinned for a known incompatibility: `tokenizers<1.0` (miditok 3.1.1 imports `tokenizers.trainers`,
removed in tokenizers 1.0).

## Audio rendering tools (not committed; live in `tools/`, gitignored)

| Tool | Version | Source | Verification | License |
|---|---|---|---|---|
| FluidSynth | 2.6.4 (win10-x64-cpp11) | GitHub release `FluidSynth/fluidsynth` | SHA-256 `c61d0a5d…6282ac4` matches the GitHub asset digest | LGPL-2.1 (used as an external program, not linked) |
| FluidR3_GM SoundFont | 3.1 (Debian `fluid-soundfont-gm_3.1-6_all.deb`) | deb.debian.org | .deb SHA-256 `9965fbcc…c2eee4c` and size match Debian's `Packages.xz` index | MIT, © 2000-2002, 2008 Frank Wen (license text in `tools/soundfonts/FluidR3_GM.copyright.txt`) |

Extracted `FluidR3_GM.sf2` SHA-256: `74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0`.

Point the app at them in `.env` (copy from `.env.example`; paths may be repo-relative):
```
NEUROSONIC_SOUNDFONT=tools/soundfonts/FluidR3_GM.sf2
NEUROSONIC_FLUIDSYNTH_BIN=tools/fluidsynth/fluidsynth-v2.6.4-win10-x64-cpp11/bin/fluidsynth.exe
```

## Frontend
```powershell
cd frontend
npm install
npm run dev        # http://127.0.0.1:5173, proxies /api to 127.0.0.1:8000
```
Start the backend first: `.venv\Scripts\python.exe scripts\serve.py`.

## Known platform constraints (measured 2026-12-24)
- **WDDM sysmem fallback.** When VRAM runs out, the NVIDIA Windows driver can spill into system RAM
  instead of raising out-of-memory (observed: 27 GB "peak" on the 16 GB card, step time ~40x slower).
  The trainer and VRAM sweep cap the allocator with `torch.cuda.set_per_process_memory_fraction`
  (`train.max_vram_fraction`, default 0.9) so this becomes a real OOM. You can also set
  *NVIDIA Control Panel → Manage 3D settings → CUDA - Sysmem Fallback Policy → Prefer No Sysmem
  Fallback* for the venv's `python.exe` (a system setting; optional).
- **cuDNN LSTM dropout crash at exit.** `nn.LSTM(num_layers>1, dropout>0)` in training mode makes
  the process crash at interpreter exit (0xC0000409) with torch 2.11 / cuDNN 9.19. The LSTM model
  uses stacked single-layer LSTMs with explicit dropout instead (same computation).
- `torch.compile` is unavailable (no Triton on native Windows). FlashAttention SDPA kernels are not
  in this build; the memory-efficient and cuDNN attention kernels work (FP16/BF16).
