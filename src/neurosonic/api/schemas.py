from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LoadModelRequest(BaseModel):
    run_id: str
    checkpoint: Literal["best", "last"] = "best"


class GenerateRequest(BaseModel):
    max_new_tokens: int = Field(1024, ge=16)
    temperature: float = Field(1.0, gt=0.0, le=3.0)
    top_k: int = Field(0, ge=0)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    num_samples: int = Field(1, ge=1)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    # Continuation: id from POST /api/uploads; the first `prompt_tokens` tokens become the prompt.
    upload_id: str | None = None
    prompt_tokens: int = Field(256, ge=1, le=4096)
    # Conditioning (only for models whose tokenizer has control tokens; see GET /api/models/active):
    # style e.g. "lakh"; composer only with style "maestro"; instruments are GM family names
    # ("piano", "bass", "drums", ...), defaulting to those of the upload.
    style: str | None = Field(None, max_length=40)
    composer: str | None = Field(None, max_length=40)
    instruments: list[str] | None = Field(None, max_length=17)
    # Post-processing of the decoded MIDI (not model conditioning).
    transpose: int = Field(0, ge=-24, le=24)
    tempo_scale: float = Field(1.0, ge=0.25, le=4.0)
    max_seconds: float | None = Field(None, gt=0, le=1800)
    render_audio: bool = False
    label: str | None = Field(None, max_length=120)


class JobOut(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    created: str
    finished: str | None = None
    error: str | None = None
    generation_ids: list[str] = []
