import pytest
import torch

from neurosonic.inference.sampling import SamplingConfig, filter_logits, generate
from neurosonic.models.lstm import LSTMLM, LSTMConfig


def test_top_k_keeps_k():
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    out = filter_logits(logits, top_k=2)
    assert torch.isfinite(out).sum() == 2 and torch.isfinite(out[0, [1, 2]]).all()


def test_top_p_keeps_smallest_nucleus():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    out = filter_logits(logits, top_p=0.7)
    assert torch.isfinite(out[0]).tolist() == [True, True, False, False]
    assert torch.isfinite(filter_logits(logits, top_p=0.4)[0]).tolist() == [True, False, False, False]


def _model():
    torch.manual_seed(0)
    return LSTMLM(LSTMConfig(vocab_size=20, emb_dim=8, hidden_dim=16, num_layers=1, dropout=0.0))


class _Stateless(torch.nn.Module):
    """Wrap the LSTM so it returns logits only and must re-read the whole context."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x)[0]


def test_seeded_generation_is_reproducible_and_respects_limits():
    m = _model()
    cfg = SamplingConfig(max_new_tokens=15, num_samples=3, seed=5, forbid_ids=[0])
    a = generate(m, [1, 2, 3], cfg, device="cpu")
    b = generate(m, [1, 2, 3], cfg, device="cpu")
    assert a == b and len(a) == 3 and all(len(s) == 15 for s in a)
    assert all(0 not in s for s in a)


def test_stateful_and_stateless_paths_agree():
    m = _model()
    cfg = SamplingConfig(max_new_tokens=10, seed=3)
    assert generate(m, [1, 2], cfg, "cpu") == generate(_Stateless(m), [1, 2], cfg, "cpu")


def test_eos_truncates():
    m = _model()
    cfg = SamplingConfig(max_new_tokens=200, seed=1, eos_id=7, num_samples=4)
    for s in generate(m, [1], cfg, "cpu"):
        assert 7 not in s[:-1]


def test_batched_prompts_match_individual_runs_in_shape_and_validate():
    m = _model()
    out = generate(m, [[1, 2, 3], [4, 5, 6]], SamplingConfig(max_new_tokens=7, seed=2), "cpu")
    assert len(out) == 2 and all(len(s) == 7 for s in out)
    with pytest.raises(ValueError):
        generate(m, [[1, 2], [3]], SamplingConfig(max_new_tokens=4), "cpu")
    with pytest.raises(ValueError):
        generate(m, [[1, 2], [3, 4]], SamplingConfig(max_new_tokens=4, num_samples=2), "cpu")


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        generate(_model(), [1], SamplingConfig(temperature=0), "cpu")
    with pytest.raises(ValueError):
        generate(_model(), [], SamplingConfig(), "cpu")
