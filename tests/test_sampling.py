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


# --- trill limit -------------------------------------------------------------------------------
V_TRILL = 20
PITCH_OF = [-1, -1, -1] + list(range(60, 70)) + [-1] * 7   # ids 3..12 are pitches 60..69; 13+ e.g. drums


class _Trill(torch.nn.Module):
    """Always strongly predicts the token two steps back, i.e. continues any A B A B pattern."""

    def forward(self, x):
        logits = torch.zeros(x.size(0), x.size(1), V_TRILL)
        logits[torch.arange(x.size(0)), -1, x[:, -2]] = 20.0
        return logits


def _longest_alternation(ids):
    p = [PITCH_OF[i] for i in ids if PITCH_OF[i] >= 0]
    best = run = 1 if p else 0
    for k in range(1, len(p)):
        if k >= 2 and p[k] == p[k - 2] and p[k] != p[k - 1]:
            run += 1
        else:
            run = 2 if p[k] != p[k - 1] else 1
        best = max(best, run)
    return best


def test_trill_limit_caps_alternation():
    prompt = [3, 4]
    free = generate(_Trill(), prompt, SamplingConfig(max_new_tokens=60, seed=0, context_limit=8), "cpu")[0]
    assert _longest_alternation(prompt + free) == 62           # unguarded: one long trill
    cfg = SamplingConfig(max_new_tokens=60, seed=0, context_limit=8, max_alternation=8, pitch_of=PITCH_OF)
    capped = generate(_Trill(), prompt, cfg, "cpu")[0]
    assert _longest_alternation(prompt + capped) <= 8
    assert len(capped) == 60


def test_trill_limit_leaves_short_trills_and_drums_alone():
    base = SamplingConfig(max_new_tokens=20, seed=1, context_limit=8)
    guarded = SamplingConfig(max_new_tokens=20, seed=1, context_limit=8, max_alternation=40, pitch_of=PITCH_OF)
    assert generate(_Trill(), [3, 4], base, "cpu") == generate(_Trill(), [3, 4], guarded, "cpu")   # 22 < 40
    tight = SamplingConfig(max_new_tokens=40, seed=1, context_limit=8, max_alternation=4, pitch_of=PITCH_OF)
    drums = [14, 15]                                       # not pitches: never counted, never blocked
    assert generate(_Trill(), drums, SamplingConfig(max_new_tokens=40, seed=1, context_limit=8), "cpu") == \
        generate(_Trill(), drums, tight, "cpu")


def test_trill_limit_batched_rows_are_independent():
    cfg = SamplingConfig(max_new_tokens=30, seed=2, context_limit=8, max_alternation=6, pitch_of=PITCH_OF)
    a, b = generate(_Trill(), [[3, 4], [14, 15]], cfg, "cpu")
    assert _longest_alternation([3, 4, *a]) <= 6
    assert b == [14, 15] * 15                               # the drum row keeps alternating


def test_trill_limit_validation():
    with pytest.raises(ValueError):
        generate(_Trill(), [3, 4], SamplingConfig(max_alternation=8), "cpu")          # no pitch_of
    with pytest.raises(ValueError):
        generate(_Trill(), [3, 4], SamplingConfig(max_alternation=2, pitch_of=PITCH_OF), "cpu")


def test_trill_limit_with_multitrack_tokenizer():
    pytest.importorskip("miditok")
    from neurosonic.tokenization.miditok_tok import COND_END, MiditokTokenizer, TokenizerSpec

    tok = MiditokTokenizer(TokenizerSpec(merge_tracks=False, use_programs=True, use_tempos=True,
                                         control_tokens=["style:lakh", "inst:piano", "inst:drums", COND_END]))
    of, _ = tok.pitch_table()
    torch.manual_seed(0)
    m = LSTMLM(LSTMConfig(vocab_size=tok.vocab_size, emb_dim=8, hidden_dim=16, num_layers=1, dropout=0.0))
    prefix = tok.prefix_ids(["style:lakh", "inst:piano", "inst:drums"])
    cfg = SamplingConfig(max_new_tokens=64, seed=3, max_alternation=8, pitch_of=of,
                         forbid_ids=[tok.pad_id, tok.bos_id, *tok.control_ids.values()])
    out = generate(m, prefix, cfg, "cpu")[0]
    assert len(out) == 64 and all(i < tok.base_vocab_size or i == tok.eos_id for i in out)
    tok.decode_score(prefix + out)                         # still decodes
