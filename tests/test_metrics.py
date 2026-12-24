import numpy as np
import pytest

from neurosonic.eval import metrics as m


def scale(n=16, start=60, step=0.25, dur=0.2, vel=80, t0=0.0):
    return np.array([[t0 + i * step, dur, start + (i % 8), vel] for i in range(n)], dtype=float)


def test_histograms_are_normalized_and_fixed_size():
    h = m.histograms(scale())
    for k, v in h.items():
        assert len(v) == len(m.BINS[k]) - 1
        assert v.sum() == pytest.approx(1.0)


def test_identical_distributions():
    a = m.histograms(scale())["pitch"]
    assert m.overlap_area(a, a) == pytest.approx(1.0)
    assert m.js_divergence(a, a) == pytest.approx(0.0)


def test_disjoint_distributions():
    a = m.histograms(scale(start=30))["pitch"]
    b = m.histograms(scale(start=90))["pitch"]
    assert m.overlap_area(a, b) == 0.0
    assert m.js_divergence(a, b) == pytest.approx(1.0)


def test_repetition_detects_loops():
    loop = np.array([60, 62, 64, 65] * 10)
    rand = np.random.default_rng(0).integers(40, 90, 40)
    assert m.ngram_repetition(loop, 4) > 0.8
    assert m.ngram_repetition(rand, 4) < 0.1
    assert m.longest_repeat_fraction(np.array([1, 2, 3, 4, 1, 2, 3, 4])) == pytest.approx(0.5)
    assert m.longest_repeat_fraction(np.arange(20)) == 0.0


def test_polyphony_and_silence():
    chord = np.array([[0, 1, 60, 80], [0, 1, 64, 80], [0, 1, 67, 80], [2, 1, 60, 80]], dtype=float)
    f = m.features(chord)
    assert f["polyphony_max"] == 3
    assert 0.2 < f["silence_ratio"] < 0.5


def test_validity_flags_problems():
    assert m.validity(scale())["valid"]
    bad = scale()
    bad[0, m.PITCH] = 10
    bad[1, m.DUR] = 0
    v = m.validity(bad)
    assert not v["valid"]
    assert set(v["reasons"]) == {"pitch_outside_piano_range", "zero_duration_notes"}
    assert m.validity([])["reasons"] == ["no_notes"]


def test_diversity_identical_vs_different():
    same = m.diversity([scale(), scale()])
    diff = m.diversity([scale(start=40), scale(start=75)])
    assert same["pairwise_pitch_class_js_mean"] == pytest.approx(0.0)
    assert diff["pairwise_pitch_class_js_mean"] > 0


def test_copy_detection_is_transposition_invariant():
    rng = np.random.default_rng(1)
    pitches = rng.integers(48, 84, 60)
    train = np.array([[i * 0.25, 0.2, p, 80] for i, p in enumerate(pitches)], dtype=float)
    idx = m.NgramIndex(n=8)
    idx.add([train])
    copied = train.copy()
    copied[:, m.PITCH] += 3
    r = idx.copied_fraction(copied)
    assert r["copied_fraction"] == pytest.approx(1.0)
    assert r["longest_copied_run_notes"] == 60      # the whole 60-note melody is copied
    novel = np.array([[i * 0.25, 0.2, p, 80] for i, p in enumerate(rng.integers(48, 84, 60))], float)
    assert idx.copied_fraction(novel)["copied_fraction"] < 0.05


def test_compare_distributions_keys():
    r = m.compare_distributions([scale()], [scale(start=62)])
    assert set(r) == set(m.BINS)
    assert 0 <= r["pitch"]["overlap_area"] <= 1


def test_longest_alternation():
    from neurosonic.eval.metrics import longest_alternation

    def mel(pitches):
        return np.array([[i * 0.25, 0.2, p, 80] for i, p in enumerate(pitches)], dtype=float)

    assert longest_alternation(mel([60, 62, 64, 65, 67, 69])) == 0           # a scale
    assert longest_alternation(mel([60, 61] * 10)) == 20                     # 20-note trill
    assert longest_alternation(mel([55, 57, 59] + [60, 61] * 5 + [70, 72])) == 10
