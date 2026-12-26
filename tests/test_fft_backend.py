import numpy as np
import pytest
from adaptive_sdr.phy.fft_backend import transform,benchmark

@pytest.mark.parametrize("size",[16,64,1024])
@pytest.mark.parametrize("batch",[1,8])
def test_cpu(size,batch):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(batch,size))+1j*rng.normal(size=(batch,size))
    y=transform(x)
    np.testing.assert_allclose(y,np.fft.fft(x,axis=-1,norm="ortho"))
    np.testing.assert_allclose(transform(y,inverse=True),x,atol=1e-12)

@pytest.mark.parametrize("inverse",[False,True])
def test_cuda(inverse):
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng=np.random.default_rng(42)
    x=rng.normal(size=(16,1024))+1j*rng.normal(size=(16,1024))
    np.testing.assert_allclose(transform(x,inverse,"cuda"),transform(x,inverse),atol=1e-10,rtol=1e-10)

def test_benchmark():
    assert benchmark(np.ones((4,64)),repeats=2)>0

def test_invalid():
    with pytest.raises(ValueError):
        transform([])
    with pytest.raises(ValueError):
        transform([np.nan])
    with pytest.raises(ValueError):
        transform([1],backend="unknown")
    with pytest.raises(ValueError):
        benchmark([1],repeats=0)
