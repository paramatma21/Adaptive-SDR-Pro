import numpy as np
import pytest
from adaptive_sdr.phy.fast_sync import correct_cpu,correct_cuda,flat_cpu,flat_cuda
from adaptive_sdr.phy.carrier import correct_frequency
from adaptive_sdr.phy.equalization import equalize_flat


def test_cpu():
    x=np.random.default_rng(42).normal(size=4096)+1j
    np.testing.assert_allclose(correct_cpu(x,4e6,1234),correct_frequency(x,4e6,1234))
    np.testing.assert_allclose(flat_cpu(x,0.3+0.2j,0.01),equalize_flat(x,0.3+0.2j,0.01))


def test_cuda():
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x=np.random.default_rng(42).normal(size=4096)+1j
    np.testing.assert_allclose(correct_cuda(x,4e6,1234),correct_cpu(x,4e6,1234),atol=1e-10)
    np.testing.assert_allclose(flat_cuda(x,0.3+0.2j,0.01),flat_cpu(x,0.3+0.2j,0.01),atol=1e-10)


def test_invalid():
    with pytest.raises(ValueError):
        correct_cpu([1],0,1)
