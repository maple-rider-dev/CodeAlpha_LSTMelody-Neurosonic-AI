"""Inference service: active model, single-GPU job queue, generation storage, uploads."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..eval import metrics
from ..inference.loader import LoadedModel, load_model
from ..inference.sampling import SamplingConfig, generate
from ..midi_io import load_notes, postprocess_midi
from ..render.audio import RenderError, render_status, render_wav
from ..tokenization import conditioning
from .schemas import GenerateRequest
from .settings import Settings

ID_RE = re.compile(r"^[a-f0-9]{32}$")


def symusic_score(path: Path):
    import symusic
    return symusic.Score(str(path))


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class NotFound(LookupError):
    pass


class Conflict(RuntimeError):
    pass


@dataclass
class Job:
    job_id: str
    status: str = "queued"
    created: str = field(default_factory=now)
    finished: str | None = None
    error: str | None = None
    generation_ids: list[str] = field(default_factory=list)


class InferenceService:
    def __init__(self, settings: Settings, model_loader: Callable[..., LoadedModel] = load_model):
        self.s = settings
        self._loader = model_loader
        self._lock = threading.Lock()          # guards self.active
        self.active: LoadedModel | None = None
        self.jobs: dict[str, Job] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")  # one GPU -> one worker
        for d in (settings.generations_dir, settings.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ models
    def load(self, run_id: str, checkpoint: str) -> dict:
        lm = self._loader(self.s.runs_dir, run_id, checkpoint, self.s.device)
        with self._lock:
            old, self.active = self.active, lm
        del old
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        return lm.info()

    def unload(self) -> None:
        with self._lock:
            self.active = None

    # ------------------------------------------------------------------ uploads
    def save_upload(self, filename: str, data: bytes) -> dict:
        from ..data.inventory import analyze_midi

        if len(data) > self.s.max_upload_bytes:
            raise ValueError(f"file larger than {self.s.max_upload_bytes // 2**20} MiB")
        if data[:4] != b"MThd":
            raise ValueError("not a Standard MIDI File (missing MThd header)")
        uid = uuid.uuid4().hex
        d = self.s.uploads_dir / uid
        d.mkdir(parents=True)
        path = d / "upload.mid"
        path.write_bytes(data)
        info = analyze_midi(path, rel=Path(filename).name[:200])
        if info.status in ("corrupt", "empty"):
            shutil.rmtree(d, ignore_errors=True)
            raise ValueError(f"MIDI rejected: {info.status} ({info.error or 'no notes'})")
        meta = {"upload_id": uid, "filename": Path(filename).name[:200], "created": now(),
                "info": info.to_dict()}
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def upload_path(self, uid: str) -> Path:
        if not ID_RE.match(uid or ""):
            raise NotFound("invalid upload id")
        p = self.s.uploads_dir / uid / "upload.mid"
        if not p.is_file():
            raise NotFound("upload not found")
        return p

    # ------------------------------------------------------------------ generation
    def submit(self, req: GenerateRequest) -> Job:
        if self.active is None:
            raise Conflict("no model loaded; POST /api/models/load first")
        if req.max_new_tokens > self.s.max_new_tokens_limit:
            raise ValueError(f"max_new_tokens must be <= {self.s.max_new_tokens_limit}")
        if req.num_samples > self.s.max_samples_limit:
            raise ValueError(f"num_samples must be <= {self.s.max_samples_limit}")
        upload = self.upload_path(req.upload_id) if req.upload_id else None   # validate before queueing
        controls = self.controls_for(self.active, req, upload)
        if req.render_audio and not render_status()["available"]:
            raise Conflict("audio rendering unavailable: FluidSynth/SoundFont not configured")
        job = Job(uuid.uuid4().hex)
        self.jobs[job.job_id] = job
        self._pool.submit(self._run, job, req, controls)
        return job

    @staticmethod
    def controls_for(lm: LoadedModel, req: GenerateRequest, upload: Path | None) -> list[str]:
        """Validated conditioning controls; ValueError (400) for an invalid combination."""
        score = None
        if upload is not None and req.instruments is None and conditioning.options(lm.tokenizer):
            import symusic
            score = symusic.Score(str(upload))
        return conditioning.build_controls(lm.tokenizer, req.style, req.composer, req.instruments, score)

    def _run(self, job: Job, req: GenerateRequest, controls: list[str] | None = None) -> None:
        job.status = "running"
        try:
            with self._lock:
                lm = self.active
            if lm is None:
                raise Conflict("model was unloaded")
            job.generation_ids = self._generate(lm, req, controls or [])
            job.status = "done"
        except Exception as e:  # surfaced to the client
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"[:500]
            traceback.print_exc()
        finally:
            job.finished = now()

    def _generate(self, lm: LoadedModel, req: GenerateRequest, controls: list[str]) -> list[str]:
        tok = lm.tokenizer
        if controls:   # conditioned: [BOS, controls, cond:end] + the upload's first music tokens
            prompt = tok.prefix_ids(controls)
            if req.upload_id:
                body = tok.encode_score(symusic_score(self.upload_path(req.upload_id)), add_special=False)
                prompt += body[: req.prompt_tokens]
        elif req.upload_id:
            prompt = tok.encode_file(self.upload_path(req.upload_id))[: req.prompt_tokens]
            if tok.bos_id is not None and (not prompt or prompt[0] != tok.bos_id):
                prompt = [tok.bos_id, *prompt[: req.prompt_tokens - 1]]
        else:
            prompt = [tok.bos_id] if tok.bos_id is not None else [1]
        if not prompt:
            raise ValueError("prompt is empty after tokenization")
        forbid = [i for i in (tok.pad_id, tok.bos_id) if i is not None]
        forbid += sorted(getattr(tok, "control_ids", {}).values())   # controls only in the prefix
        seed = req.seed if req.seed is not None else secrets.randbelow(2**31)  # always recorded
        is_stateful = lm.cfg.model.type == "lstm"
        cfg = SamplingConfig(max_new_tokens=req.max_new_tokens, temperature=req.temperature,
                             top_k=req.top_k, top_p=req.top_p, num_samples=req.num_samples,
                             seed=seed, eos_id=tok.eos_id, forbid_ids=forbid,
                             context_limit=None if is_stateful else lm.cfg.data.seq_len)
        t0 = time.perf_counter()
        samples = generate(lm.model, prompt, cfg, lm.device)
        gen_time = time.perf_counter() - t0

        ids = []
        for i, new in enumerate(samples):
            gid = uuid.uuid4().hex
            d = self.s.generations_dir / gid
            d.mkdir(parents=True)
            raw = d / "raw.mid"
            tok.decode_to_file(prompt + new, raw)
            out = d / "generation.mid"
            postprocess_midi(raw, out, req.transpose, req.tempo_scale, req.max_seconds)
            notes = load_notes(out)
            meta = {
                "generation_id": gid, "created": now(), "label": req.label,
                "model": {"run_id": lm.run_id, "checkpoint": lm.checkpoint,
                          "model_type": lm.cfg.model.type, "step": lm.step},
                "request": req.model_dump(), "sample_index": i,
                "controls": controls, "seed_effective": seed, "prompt_tokens": len(prompt), "new_tokens": len(new),
                "ended_with_eos": bool(tok.eos_id is not None and new and new[-1] == tok.eos_id),
                "generation_time_s": round(gen_time, 3),
                "validity": metrics.validity(notes), "features": metrics.features(notes),
                "audio": None,
            }
            if req.render_audio:
                meta["audio"] = self._render(d)
            (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            ids.append(gid)
        return ids

    def _render(self, d: Path) -> dict:
        try:
            render_wav(d / "generation.mid", d / "generation.wav")
            return {"status": "ok", "rendered": now()}
        except RenderError as e:
            return {"status": "failed", "error": str(e)}

    # ------------------------------------------------------------------ history
    def gen_dir(self, gid: str) -> Path:
        if not ID_RE.match(gid or ""):
            raise NotFound("invalid generation id")
        d = self.s.generations_dir / gid
        if not (d / "meta.json").is_file():
            raise NotFound("generation not found")
        return d

    def gen_meta(self, gid: str) -> dict:
        return json.loads((self.gen_dir(gid) / "meta.json").read_text(encoding="utf-8"))

    def list_generations(self, limit: int = 100) -> list[dict]:
        out = []
        for d in self.s.generations_dir.iterdir():
            m = d / "meta.json"
            if m.is_file():
                meta = json.loads(m.read_text(encoding="utf-8"))
                meta["has_audio"] = (d / "generation.wav").is_file()
                out.append(meta)
        out.sort(key=lambda m: m["created"], reverse=True)
        return out[:limit]

    def render(self, gid: str) -> dict:
        d = self.gen_dir(gid)
        if not render_status()["available"]:
            raise Conflict("audio rendering unavailable: FluidSynth/SoundFont not configured")
        meta = self.gen_meta(gid)
        meta["audio"] = self._render(d)
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if meta["audio"]["status"] != "ok":
            raise RenderError(meta["audio"]["error"])
        return meta

    def delete_generation(self, gid: str) -> None:
        shutil.rmtree(self.gen_dir(gid))

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
