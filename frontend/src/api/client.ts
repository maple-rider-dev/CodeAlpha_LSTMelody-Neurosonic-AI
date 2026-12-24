import type {
  Generation, GenerateRequest, Health, Job, ModelInfo, NotesPayload, RunDetail, RunSummary, Upload,
  WaveformData, GpuSample,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, "Backend unreachable. Is scripts/serve.py running on 127.0.0.1:8000?");
  }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, msg);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),
  gpu: () => request<GpuSample>("/api/training/gpu"),

  models: () => request<{ runs: RunSummary[]; active: ModelInfo | null }>("/api/models"),
  loadModel: (run_id: string, checkpoint: "best" | "last") =>
    request<ModelInfo>("/api/models/load", json({ run_id, checkpoint })),
  unloadModel: () => request<{ active: null }>("/api/models/unload", { method: "POST" }),

  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<Upload>("/api/uploads", { method: "POST", body: fd });
  },
  uploadNotes: (id: string) => request<NotesPayload>(`/api/uploads/${id}/notes`),

  generate: (req: GenerateRequest) => request<Job>("/api/generate", json(req)),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),

  generations: (limit = 200) => request<{ generations: Generation[] }>(`/api/generations?limit=${limit}`),
  generation: (id: string) => request<Generation>(`/api/generations/${id}`),
  deleteGeneration: (id: string) => request<void>(`/api/generations/${id}`, { method: "DELETE" }),
  notes: (id: string) => request<NotesPayload>(`/api/generations/${id}/notes`),
  render: (id: string) => request<Generation>(`/api/generations/${id}/render`, { method: "POST" }),
  waveform: (id: string, buckets = 1200) =>
    request<WaveformData>(`/api/generations/${id}/waveform?buckets=${buckets}`),
  midiUrl: (id: string) => `/api/generations/${id}/midi`,
  wavUrl: (id: string) => `/api/generations/${id}/wav`,

  runs: () => request<{ runs: RunSummary[] }>("/api/training/runs"),
  run: (id: string, maxPoints = 600) => request<RunDetail>(`/api/training/runs/${id}?max_points=${maxPoints}`),
};

/** Poll a job until it finishes. Resolves with the final job; rejects on network error. */
export async function waitForJob(id: string, onUpdate?: (j: Job) => void, intervalMs = 400): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onUpdate?.(j);
    if (j.status === "done" || j.status === "failed") return j;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}
