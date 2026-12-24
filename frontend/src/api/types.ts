// Mirrors the FastAPI responses in src/neurosonic/api. Keep in sync with app.py / service.py.

export interface GpuSample {
  torch_alloc_mib?: number;
  torch_reserved_mib?: number;
  torch_peak_alloc_mib?: number;
  gpu_util_pct?: number;
  gpu_mem_used_mib?: number;
  gpu_power_w?: number;
  nvml_error?: string;
}

export interface RenderStatus {
  available: boolean;
  fluidsynth: string | null;
  soundfont: string | null;
}

export interface Health {
  status: string;
  version: string;
  cuda_available: boolean;
  device: string | null;
  model_loaded: boolean;
  render: RenderStatus;
  gpu: GpuSample;
}

export interface RunSummary {
  run_id: string;
  state: string;
  model: string | null;
  updated: string | null;
  epoch: number | null;
  epochs: number | null;
  global_step: number | null;
  best_val_loss: number | null;
  parameters: number | null;
  epochs_completed: number;
  checkpoints: { best: boolean; last: boolean };
}

export interface ModelInfo {
  run_id: string;
  checkpoint: "best" | "last";
  model_type: string;
  model_params: Record<string, unknown>;
  parameters: number;
  step: number;
  epoch: number;
  best_val_loss: number | null;
  vocab_size: number;
  seq_len: number;
  device: string;
  tokenizer: Record<string, unknown>;
  /** Conditioning values the model accepts; null for an unconditioned model. */
  controls: { style?: string[]; composer?: string[]; inst?: string[] } | null;
}

export interface GenerateRequest {
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  top_p: number;
  num_samples: number;
  seed: number | null;
  upload_id: string | null;
  prompt_tokens: number;
  style: string | null;
  composer: string | null;
  /** GM family names; null = take them from the upload. */
  instruments: string[] | null;
  transpose: number;
  tempo_scale: number;
  max_seconds: number | null;
  render_audio: boolean;
  label: string | null;
}

export interface Job {
  job_id: string;
  status: "queued" | "running" | "done" | "failed";
  created: string;
  finished: string | null;
  error: string | null;
  generation_ids: string[];
}

export interface Validity {
  valid: boolean;
  reasons: string[];
  n_notes: number;
  frac_out_of_piano_range?: number;
  frac_zero_duration?: number;
  frac_bad_velocity?: number;
  polyphony_max?: number;
}

export type Features = Record<string, number>;

export interface Generation {
  generation_id: string;
  created: string;
  label: string | null;
  model: { run_id: string; checkpoint: string; model_type: string; step: number };
  request: GenerateRequest;
  sample_index: number;
  seed_effective: number;
  controls?: string[];
  prompt_tokens: number;
  new_tokens: number;
  ended_with_eos: boolean;
  generation_time_s: number;
  validity: Validity;
  features: Features;
  audio: { status: string; error?: string; rendered?: string } | null;
  has_audio?: boolean;
}

/** [onset_s, duration_s, pitch, velocity, track_index] */
export type NoteTuple = [number, number, number, number, number];

export interface NotesPayload {
  duration_s: number;
  tracks: { index: number; name: string; program: number; is_drum: boolean; notes: number }[];
  tempos: { time_s: number; qpm: number }[];
  notes: NoteTuple[];
  truncated: boolean;
}

export interface Upload {
  upload_id: string;
  filename: string;
  created: string;
  info: { status: string; n_notes: number | null; duration_s: number | null; n_tracks: number | null;
          tempo_qpm_first: number | null; time_signatures: string[] };
}

export interface WaveformData {
  sample_rate: number;
  duration_s: number;
  min: number[];
  max: number[];
  rms: number;
  peak: number;
}

export interface StepRecord {
  type: "step";
  step: number;
  epoch: number;
  train_loss: number;
  lr: number;
  grad_norm: number;
  samples_per_s: number;
  tokens_per_s: number;
  torch_peak_alloc_mib?: number;
  gpu_util_pct?: number;
  gpu_mem_used_mib?: number;
  gpu_power_w?: number;
}

export interface EpochRecord {
  type: "epoch";
  step: number;
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_ppl: number;
  val_acc: number;
  epoch_time_s: number;
  generalization_gap: number;
  improved: boolean;
  overfitting_suspected: boolean;
  peak_vram_mib: number | null;
}

export interface RunDetail {
  run_id: string;
  status: Record<string, unknown> & { state?: string; epoch?: number; epochs?: number;
    global_step?: number; steps_per_epoch?: number; best_val_loss?: number | null; updated?: string;
    error?: string };
  config: Record<string, unknown> | null;
  env: Record<string, unknown>;
  history: unknown[];
  steps: StepRecord[];
  epochs: EpochRecord[];
}
