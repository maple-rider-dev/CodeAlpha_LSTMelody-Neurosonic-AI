"""NEUROSONIC AI HTTP API.

Run:  .venv\\Scripts\\python.exe scripts\\serve.py      (binds 127.0.0.1:8000 by default)
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .. import __version__
from ..cuda import cuda_usable
from ..inference.loader import RunNotFound, list_runs, run_path
from ..midi_io import piano_roll_payload
from ..render.audio import RenderError, render_status, waveform_peaks
from ..training.telemetry import GPUMonitor
from .schemas import GenerateRequest, JobOut, LoadModelRequest
from .service import Conflict, InferenceService, NotFound
from .settings import Settings


def _job_out(job) -> JobOut:
    return JobOut(**job.__dict__)


def create_app(settings: Settings | None = None, service: InferenceService | None = None) -> FastAPI:
    settings = settings or Settings()
    svc = service or InferenceService(settings)
    gpu = GPUMonitor()

    @asynccontextmanager
    async def lifespan(_app):
        yield
        svc.shutdown()

    app = FastAPI(title="NEUROSONIC AI", version=__version__, lifespan=lifespan)
    app.state.service = svc
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])

    def guard(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except (NotFound, RunNotFound) as e:
            raise HTTPException(404, str(e)) from e
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        except (ValueError, RenderError) as e:
            raise HTTPException(422, str(e)) from e

    # ------------------------------------------------------------------ system
    @app.get("/api/health")
    def health():
        import torch

        return {"status": "ok", "version": __version__,
                "cuda_available": cuda_usable(),
                "device": torch.cuda.get_device_name(0) if cuda_usable() else None,
                "model_loaded": svc.active is not None,
                "render": render_status(), "gpu": gpu.sample()}

    # ------------------------------------------------------------------ models
    @app.get("/api/models")
    def models():
        runs = [r for r in list_runs(settings.runs_dir) if any(r["checkpoints"].values())]
        return {"runs": runs, "active": svc.active.info() if svc.active else None}

    @app.post("/api/models/load")
    def load(req: LoadModelRequest):
        return guard(svc.load, req.run_id, req.checkpoint)

    @app.post("/api/models/unload")
    def unload():
        svc.unload()
        return {"active": None}

    @app.get("/api/models/active")
    def active():
        return {"active": svc.active.info() if svc.active else None}

    # ------------------------------------------------------------------ uploads
    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...)):
        data = await file.read(settings.max_upload_bytes + 1)
        return guard(svc.save_upload, file.filename or "upload.mid", data)

    @app.get("/api/uploads/{upload_id}/notes")
    def upload_notes(upload_id: str):
        return guard(lambda: piano_roll_payload(svc.upload_path(upload_id)))

    # ------------------------------------------------------------------ generation
    @app.post("/api/generate", response_model=JobOut, status_code=202)
    def gen(req: GenerateRequest):
        return _job_out(guard(svc.submit, req))

    @app.get("/api/jobs/{job_id}", response_model=JobOut)
    def job(job_id: str):
        j = svc.jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "job not found")
        return _job_out(j)

    @app.get("/api/generations")
    def generations(limit: int = Query(100, ge=1, le=1000)):
        return {"generations": svc.list_generations(limit)}

    @app.get("/api/generations/{gid}")
    def generation(gid: str):
        return guard(svc.gen_meta, gid)

    @app.delete("/api/generations/{gid}", status_code=204)
    def delete_generation(gid: str):
        guard(svc.delete_generation, gid)

    @app.get("/api/generations/{gid}/notes")
    def generation_notes(gid: str):
        return guard(lambda: piano_roll_payload(svc.gen_dir(gid) / "generation.mid"))

    @app.get("/api/generations/{gid}/midi")
    def download_midi(gid: str):
        p = guard(svc.gen_dir, gid) / "generation.mid"
        return FileResponse(p, media_type="audio/midi", filename=f"neurosonic_{gid[:8]}.mid")

    @app.post("/api/generations/{gid}/render")
    def render(gid: str):
        return guard(svc.render, gid)

    @app.get("/api/generations/{gid}/wav")
    def download_wav(gid: str):
        p = guard(svc.gen_dir, gid) / "generation.wav"
        if not p.is_file():
            raise HTTPException(404, "not rendered yet; POST /api/generations/{id}/render")
        return FileResponse(p, media_type="audio/wav", filename=f"neurosonic_{gid[:8]}.wav")

    @app.get("/api/generations/{gid}/waveform")
    def waveform(gid: str, buckets: int = Query(1000, ge=10, le=10000)):
        p = guard(svc.gen_dir, gid) / "generation.wav"
        if not p.is_file():
            raise HTTPException(404, "not rendered yet")
        return waveform_peaks(p, buckets)

    # ------------------------------------------------------------------ training status (read-only)
    @app.get("/api/training/runs")
    def runs():
        return {"runs": list_runs(settings.runs_dir)}

    @app.get("/api/training/runs/{run_id}")
    def run_detail(run_id: str, max_points: int = Query(500, ge=10, le=5000)):
        p = guard(run_path, settings.runs_dir, run_id)
        return _run_detail(p, max_points)

    @app.get("/api/training/gpu")
    def gpu_now():
        return gpu.sample()

    return app


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _run_detail(p: Path, max_points: int) -> dict:
    steps, epochs = [], []
    mfile = p / "metrics.jsonl"
    if mfile.is_file():
        for line in mfile.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue   # a line may be mid-write while training runs
            (epochs if rec.get("type") == "epoch" else steps).append(rec)
    if len(steps) > max_points:   # even downsampling, always keep the latest point
        stride = len(steps) / max_points
        steps = [steps[int(i * stride)] for i in range(max_points - 1)] + [steps[-1]]
    import yaml

    cfg_path = p / "config.yaml"
    return {"run_id": p.name, "status": _read(p / "status.json", {}),
            "config": yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None,
            "env": _read(p / "env.json", {}), "history": _read(p / "history.json", []),
            "steps": steps, "epochs": epochs}
