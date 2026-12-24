"""End-to-end API tests with a fake tokenizer and a tiny random LSTM on CPU."""

import time

import pytest

symusic = pytest.importorskip("symusic")
pytest.importorskip("httpx")
import torch
from fastapi.testclient import TestClient

from neurosonic.api.app import create_app
from neurosonic.api.service import InferenceService
from neurosonic.api.settings import Settings
from neurosonic.inference.loader import LoadedModel, RunNotFound
from neurosonic.models.lstm import LSTMLM, LSTMConfig
from neurosonic.training.config import from_dict

VOCAB = 40


class FakeTokenizer:
    """token t>=3 -> one quarter note of pitch 40+t; 0=PAD 1=BOS 2=EOS."""
    vocab_size, pad_id, bos_id, eos_id = VOCAB, 0, 1, 2

    def encode_file(self, path):
        s = symusic.Score(str(path))
        notes = sorted((n.time, n.pitch) for t in s.tracks for n in t.notes)
        return [1] + [min(VOCAB - 1, max(3, p - 40)) for _, p in notes]

    def decode_to_file(self, tokens, path):
        s = symusic.Score(480)
        tr = symusic.Track(program=0)
        k = 0
        for t in tokens:
            if t >= 3:
                tr.notes.append(symusic.Note(k * 480, 400, 40 + t, 80))
                k += 1
        s.tracks.append(tr)
        s.dump_midi(str(path))

    def config(self):
        return {"type": "fake"}


def _midi_bytes(tmp_path, pitches=(60, 62, 64, 65)):
    s = symusic.Score(480)
    tr = symusic.Track(program=0)
    for i, p in enumerate(pitches):
        tr.notes.append(symusic.Note(i * 480, 400, p, 90))
    s.tracks.append(tr)
    p = tmp_path / "in.mid"
    s.dump_midi(str(p))
    return p.read_bytes()


def fake_loader(runs_dir, run_id, checkpoint, device):
    if run_id != "demo":
        raise RunNotFound("run not found")
    torch.manual_seed(0)
    model = LSTMLM(LSTMConfig(vocab_size=VOCAB, emb_dim=8, hidden_dim=16, num_layers=1, dropout=0.0))
    cfg = from_dict({"model": {"type": "lstm"}, "data": {"seq_len": 32}})
    return LoadedModel(run_id, checkpoint, model.eval(), cfg, FakeTokenizer(), torch.device("cpu"),
                       10, 1, 2.5, sum(p.numel() for p in model.parameters()))


@pytest.fixture
def client(tmp_path):
    s = Settings(runs_dir=tmp_path / "runs", outputs_dir=tmp_path / "out", device="cpu")
    (tmp_path / "runs").mkdir()
    svc = InferenceService(s, model_loader=fake_loader)
    with TestClient(create_app(s, svc)) as c:
        yield c


def _wait(c, job_id, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job timed out")


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["model_loaded"] is False


def test_generate_requires_model(client):
    assert client.post("/api/generate", json={}).status_code == 409


def test_full_generation_flow(client, tmp_path):
    assert client.post("/api/models/load", json={"run_id": "nope"}).status_code == 404
    info = client.post("/api/models/load", json={"run_id": "demo"}).json()
    assert info["model_type"] == "lstm"

    up = client.post("/api/uploads", files={"file": ("motif.mid", _midi_bytes(tmp_path), "audio/midi")})
    assert up.status_code == 200, up.text
    uid = up.json()["upload_id"]
    assert len(client.get(f"/api/uploads/{uid}/notes").json()["notes"]) == 4

    r = client.post("/api/generate", json={"max_new_tokens": 32, "num_samples": 2, "seed": 3,
                                           "upload_id": uid, "transpose": 2, "label": "t"})
    assert r.status_code == 202
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done", job
    gids = job["generation_ids"]
    assert len(gids) == 2

    meta = client.get(f"/api/generations/{gids[0]}").json()
    assert meta["seed_effective"] == 3 and meta["prompt_tokens"] == 5
    assert "validity" in meta and "features" in meta
    notes = client.get(f"/api/generations/{gids[0]}/notes").json()
    assert notes["notes"][0][2] == 62            # prompt's first note (60) transposed by +2
    midi = client.get(f"/api/generations/{gids[0]}/midi")
    assert midi.status_code == 200 and midi.content[:4] == b"MThd"
    assert client.get(f"/api/generations/{gids[0]}/wav").status_code == 404

    hist = client.get("/api/generations").json()["generations"]
    assert {g["generation_id"] for g in hist} == set(gids)
    assert client.delete(f"/api/generations/{gids[0]}").status_code == 204
    assert client.get(f"/api/generations/{gids[0]}").status_code == 404


def test_same_seed_same_output(client):
    client.post("/api/models/load", json={"run_id": "demo"})
    outs = []
    for _ in range(2):
        j = _wait(client, client.post("/api/generate", json={"max_new_tokens": 24, "seed": 11}).json()["job_id"])
        outs.append(client.get(f"/api/generations/{j['generation_ids'][0]}/notes").json()["notes"])
    assert outs[0] == outs[1]


def test_upload_validation(client):
    r = client.post("/api/uploads", files={"file": ("x.mid", b"not midi", "audio/midi")})
    assert r.status_code == 422
    big = b"MThd" + b"\0" * (6 * 2**20)
    assert client.post("/api/uploads", files={"file": ("x.mid", big, "audio/midi")}).status_code == 422


@pytest.mark.parametrize("bad", ["..%2F..%2Fetc", "zzz", "0" * 31])
def test_bad_ids_rejected(client, bad):
    assert client.get(f"/api/generations/{bad}").status_code == 404
    assert client.get(f"/api/training/runs/{bad}").status_code == 404


def test_request_limits(client):
    client.post("/api/models/load", json={"run_id": "demo"})
    assert client.post("/api/generate", json={"max_new_tokens": 10**6}).status_code == 422
    assert client.post("/api/generate", json={"temperature": 0}).status_code == 422
    assert client.post("/api/generate", json={"num_samples": 50}).status_code == 422


def test_training_status_endpoints(client, tmp_path):
    import json

    run = tmp_path / "runs" / "lstm_x_20260101_000000"
    run.mkdir()
    (run / "config.yaml").write_text("name: lstm_x\n")
    (run / "status.json").write_text(json.dumps({"state": "running", "epoch": 1, "updated": "2026"}))
    (run / "metrics.jsonl").write_text(
        "\n".join(json.dumps({"type": "step", "step": i, "train_loss": 5 - i * 0.01}) for i in range(50))
        + '\n{"type": "epoch", "step": 50, "val_loss": 4.0}\n{"partial')
    runs = client.get("/api/training/runs").json()["runs"]
    assert runs[0]["run_id"] == run.name and runs[0]["state"] == "running"
    d = client.get(f"/api/training/runs/{run.name}?max_points=10").json()
    assert len(d["steps"]) == 10 and d["steps"][-1]["step"] == 49
    assert d["epochs"][0]["val_loss"] == 4.0


def test_unconditioned_model_rejects_controls(client):
    client.post("/api/models/load", json={"run_id": "demo"})
    assert client.get("/api/models/active").json()["active"]["controls"] is None
    assert client.post("/api/generate", json={"style": "lakh"}).status_code == 422


def cond_loader(runs_dir, run_id, checkpoint, device):
    from neurosonic.tokenization.miditok_tok import COND_END, MiditokTokenizer, TokenizerSpec

    tok = MiditokTokenizer(TokenizerSpec(merge_tracks=False, use_programs=True, use_tempos=True,
                                         control_tokens=["style:maestro", "style:lakh", "composer:bach",
                                                         "composer:other", "inst:piano", "inst:bass",
                                                         "inst:drums", COND_END]))
    torch.manual_seed(0)
    model = LSTMLM(LSTMConfig(vocab_size=tok.vocab_size, emb_dim=8, hidden_dim=16, num_layers=1, dropout=0.0))
    cfg = from_dict({"model": {"type": "lstm"}, "data": {"seq_len": 32}})
    return LoadedModel(run_id, checkpoint, model.eval(), cfg, tok, torch.device("cpu"), 1, 1, None,
                       sum(p.numel() for p in model.parameters()))


def test_conditioned_generation(tmp_path):
    s = Settings(runs_dir=tmp_path / "runs", outputs_dir=tmp_path / "out", device="cpu")
    (tmp_path / "runs").mkdir()
    with TestClient(create_app(s, InferenceService(s, model_loader=cond_loader))) as c:
        info = c.post("/api/models/load", json={"run_id": "cond"}).json()
        assert info["controls"] == {"style": ["maestro", "lakh"], "composer": ["bach", "other"],
                                    "inst": ["piano", "bass", "drums"]}
        for bad in ({}, {"style": "jazz", "instruments": ["piano"]}, {"style": "lakh"},
                    {"style": "lakh", "instruments": ["kazoo"]},
                    {"style": "lakh", "composer": "bach", "instruments": ["piano"]},
                    {"style": "maestro", "composer": "liszt", "instruments": ["piano"]}):
            assert c.post("/api/generate", json={"max_new_tokens": 16, **bad}).status_code == 422, bad
        r = c.post("/api/generate", json={"max_new_tokens": 48, "seed": 1, "style": "lakh",
                                          "instruments": ["drums", "bass", "bass"]})
        job = _wait(c, r.json()["job_id"])
        assert job["status"] == "done", job
        meta = c.get(f"/api/generations/{job['generation_ids'][0]}").json()
        assert meta["controls"] == ["style:lakh", "inst:bass", "inst:drums"]   # training order, deduped
        assert meta["prompt_tokens"] == 5                                      # BOS, style, 2 inst, cond:end
        # maestro defaults the composer; an upload supplies the instruments
        uid = c.post("/api/uploads", files={"file": ("m.mid", _midi_bytes(tmp_path), "audio/midi")}).json()["upload_id"]
        job = _wait(c, c.post("/api/generate", json={"max_new_tokens": 16, "style": "maestro",
                                                     "upload_id": uid, "prompt_tokens": 8}).json()["job_id"])
        meta = c.get(f"/api/generations/{job['generation_ids'][0]}").json()
        assert meta["controls"] == ["style:maestro", "composer:other", "inst:piano"]
        assert meta["prompt_tokens"] == 5 + 8
