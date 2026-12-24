"""Transformer LM: causality, KV-cache equivalence, cache overflow, sampling and training (CPU)."""

import pytest
import torch

from neurosonic.inference.sampling import SamplingConfig, generate
from neurosonic.models.transformer import TransformerConfig, TransformerLM

V = 20


def _model(**kw):
    torch.manual_seed(0)
    p = {"vocab_size": V, "d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "max_len": 16}
    p.update(kw)
    return TransformerLM(TransformerConfig(**p)).eval()


def test_output_shape_and_causality():
    m = _model()
    x = torch.randint(1, V, (2, 12))
    y = x.clone()
    y[:, 7:] = (y[:, 7:] % (V - 1)) + 1            # change only the future
    a, b = m(x), m(y)
    assert a.shape == (2, 12, V)
    torch.testing.assert_close(a[:, :7], b[:, :7])
    assert not torch.allclose(a[:, 7:], b[:, 7:])


def test_tied_weights_and_baseline_size():
    m = TransformerLM(TransformerConfig(vocab_size=347))
    assert m.head.weight is m.emb.weight
    assert 24e6 < m.num_parameters() < 27e6          # comparable to the 23.8M-parameter LSTM


@torch.no_grad()
def test_kv_cache_matches_full_forward_within_window():
    m = _model()
    x = torch.randint(1, V, (3, 14))
    full = m(x)
    cache = m.new_cache(16)
    logits, cache = m(x[:, :5], cache)
    torch.testing.assert_close(logits, full[:, :5], atol=1e-5, rtol=1e-5)
    for t in range(5, 14):
        logits, cache = m(x[:, t:t + 1], cache)
        torch.testing.assert_close(logits[:, -1], full[:, t], atol=1e-5, rtol=1e-5)
    assert cache.length == 14


@torch.no_grad()
def test_cache_overflow_recomputes_recent_half_exactly():
    m = _model()
    W = 8
    seq = torch.randint(1, V, (2, 40))
    cache = m.new_cache(W)
    logits, cache = m(seq[:, :10], cache)            # longer than the window: last W tokens kept
    assert cache.length == W and torch.equal(cache.tokens, seq[:, 2:10])
    lengths = []
    for t in range(10, 40):
        logits, cache = m(seq[:, t:t + 1], cache)
        lengths.append(cache.length)
        # every prediction equals a fresh forward pass over exactly the tokens in the cache
        torch.testing.assert_close(logits[:, -1], m(cache.tokens)[:, -1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache.tokens[:, -1], seq[:, t])
    assert max(lengths) == W and min(lengths) == W // 2


def test_cache_rejects_multi_token_step_after_prefill():
    m = _model()
    _, cache = m(torch.tensor([[1, 2, 3]]), m.new_cache(16))
    with pytest.raises(ValueError):
        m(torch.tensor([[4, 5]]), cache)


def test_generate_cached_equals_uncached():
    m = _model()
    base = SamplingConfig(max_new_tokens=10, seed=4, num_samples=2, context_limit=16)
    a = generate(m, [1, 2, 3], base, "cpu")
    b = generate(m, [1, 2, 3], SamplingConfig(**{**base.__dict__, "use_cache": False}), "cpu")
    assert a == b and all(len(s) == 10 for s in a)


def test_generate_past_the_window():
    m = _model()
    out = generate(m, [1, 2, 3], SamplingConfig(max_new_tokens=50, seed=1, context_limit=16), "cpu")
    assert len(out[0]) == 50 and all(0 <= t < V for t in out[0])


def test_invalid_head_config():
    with pytest.raises(ValueError):
        TransformerConfig(vocab_size=V, d_model=30, n_heads=4)
