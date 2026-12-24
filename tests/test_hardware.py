import pytest
import torch

from neurosonic import hardware
from neurosonic.cuda import cuda_usable

gpu = pytest.mark.skipif(not cuda_usable(), reason="CUDA GPU not available")


def test_environment_info_has_core_fields():
    info = hardware.environment_info()
    for key in ("python", "torch", "cuda_available"):
        assert key in info


@gpu
@pytest.mark.gpu
def test_fp32_matmul_is_accurate():
    torch.backends.cuda.matmul.allow_tf32 = False
    r = hardware.matmul_probe(torch.float32, n=1024)
    assert r["ok"], r
    assert r["rel_error_vs_fp64"] < 1e-5


@gpu
@pytest.mark.gpu
def test_fp32_training_step_learns():
    r = hardware.amp_train_step_probe(None, steps=10)
    assert r["ok"], r
