"""Trainer tests on a tiny synthetic token cache, on CPU (deterministic, no GPU needed)."""

import json

import numpy as np
import pytest
import torch

from neurosonic.tokenization.cache import write_cache_meta, write_split
from neurosonic.training.config import from_dict
from neurosonic.training.dataset import IGNORE_INDEX, RandomWindowDataset, SequentialWindowDataset
from neurosonic.training.trainer import Trainer

VOCAB, PAD = 24, 0


def _cache(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "cache"
    for split, n in (("train", 6), ("validation", 2), ("test", 2)):
        # repeating pattern so the model can actually learn something
        seqs = {f"{split}_{i}": [1 + (j % 8) for j in range(int(rng.integers(40, 120)))] for i in range(n)}
        write_split(d, split, seqs, VOCAB)
    write_cache_meta(d, {"vocab_size": VOCAB, "pad_id": PAD})
    return d


LSTM = {"type": "lstm", "params": {"emb_dim": 16, "hidden_dim": 32, "num_layers": 2,
                                   "dropout": 0.1, "tie_weights": True}}
TRANSFORMER = {"type": "transformer", "params": {"d_model": 32, "n_layers": 2, "n_heads": 4,
                                                 "dropout": 0.1, "max_len": 16}}


def _cfg(tmp_path, cache, model=LSTM, **train):
    t = {"batch_size": 4, "epochs": 3, "lr": 3e-3, "warmup_steps": 2, "log_every_steps": 2,
         "precision": "fp32", "early_stopping_patience": 0, "seed": 7}
    t.update(train)
    return from_dict({
        "name": "t", "runs_dir": str(tmp_path / "runs"),
        "data": {"cache_dir": str(cache), "seq_len": 16, "train_samples_per_epoch": 32,
                 "val_max_windows": 8, "num_workers": 0, "pin_memory": False},
        "model": model,
        "train": t,
    })


def test_random_windows_are_deterministic_and_shifted(tmp_path):
    cache = _cache(tmp_path)
    ds = RandomWindowDataset(cache, "train", 16, 10, seed=1, pad_id=PAD)
    x1, y1 = ds[3]
    x2, y2 = ds[3]
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(x1[1:], y1[:-1])
    epoch0 = torch.stack([ds[i][0] for i in range(10)])
    ds.set_epoch(1)
    epoch1 = torch.stack([ds[i][0] for i in range(10)])
    assert not torch.equal(epoch0, epoch1)


def test_short_sequences_are_padded_and_ignored(tmp_path):
    d = tmp_path / "c"
    write_split(d, "validation", {"a": [1, 2, 3]}, VOCAB)
    ds = SequentialWindowDataset(d, "validation", 8, PAD)
    x, y = ds[0]
    assert x.tolist()[:3] == [1, 2, 3] and y.tolist()[:2] == [2, 3]
    assert (y[2:] == IGNORE_INDEX).all()


def test_training_reduces_loss_and_writes_artifacts(tmp_path):
    cache = _cache(tmp_path)
    tr = Trainer(_cfg(tmp_path, cache), device="cpu")
    res = tr.fit()
    h = res["history"]
    assert len(h) == 3 and h[-1]["val_loss"] < h[0]["val_loss"]
    run = tr.run_dir
    for f in ("config.yaml", "env.json", "status.json", "metrics.jsonl", "history.json",
              "checkpoints/last.pt", "checkpoints/best.pt"):
        assert (run / f).exists(), f
    assert json.loads((run / "status.json").read_text())["state"] == "completed"


def test_transformer_trains(tmp_path):
    cache = _cache(tmp_path)
    tr = Trainer(_cfg(tmp_path, cache, model=TRANSFORMER), device="cpu")
    h = tr.fit()["history"]
    assert len(h) == 3 and h[-1]["val_loss"] < h[0]["val_loss"]


@pytest.mark.parametrize("model", [LSTM, TRANSFORMER], ids=["lstm", "transformer"])
def test_resume_is_exact(tmp_path, model):
    cache = _cache(tmp_path)
    a = Trainer(_cfg(tmp_path / "a", cache, model=model), device="cpu", max_steps=6)
    a.fit()
    b = Trainer(_cfg(tmp_path / "b", cache, model=model), device="cpu", max_steps=3)
    b.fit()
    b2 = Trainer(None, resume=b.run_dir / "checkpoints" / "last.pt", device="cpu", max_steps=6)
    b2.fit()
    sa, sb = a.model.state_dict(), b2.model.state_dict()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


def test_early_stopping(tmp_path):
    cache = _cache(tmp_path)
    tr = Trainer(_cfg(tmp_path, cache, epochs=20, lr=0.0, warmup_steps=0,
                      early_stopping_patience=2), device="cpu")
    res = tr.fit()
    assert res["stop_reason"] == "early_stopping"
    assert len(res["history"]) == 3   # epoch 0 sets best, then 2 epochs without improvement


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError):
        from_dict({"train": {"batchsize": 3}})
