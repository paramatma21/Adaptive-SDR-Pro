import numpy as np
import pytest
from adaptive_sdr.phy.adaptive_equalizer import AdaptiveEqualizer


@pytest.mark.parametrize("method",["lms","nlms","rls"])
def test_flat(method):
    rng=np.random.default_rng(42)
    x=rng.choice([-1,1],2000)+1j*rng.choice([-1,1],2000)
    y=x*(0.5+0.3j)
    a=AdaptiveEqualizer(1,method)
    a.process(y[:1500],x[:1500])
    np.testing.assert_allclose(a.process(y[1500:]),x[1500:],atol=0.001)


@pytest.mark.parametrize("method",["lms","nlms","rls"])
def test_multipath(method):
    rng=np.random.default_rng(42)
    x=rng.choice([-1,1],4000).astype(complex)
    y=np.convolve(x,[1,0.25j])[:len(x)]
    a=AdaptiveEqualizer(8,method,step=0.05)
    a.process(y[:3000],x[:3000])
    assert np.mean(abs(a.process(y[3000:])-x[3000:])**2)<0.001


@pytest.mark.parametrize("method",["lms","nlms","rls"])
def test_streaming(method):
    x=np.random.default_rng(42).normal(size=300)
    a=AdaptiveEqualizer(4,method)
    y=a.process(x,x)
    b=AdaptiveEqualizer(4,method)
    z=np.r_[b.process(x[:123],x[:123]),b.process(x[123:],x[123:])]
    np.testing.assert_allclose(y,z)
    np.testing.assert_allclose(a.weights,b.weights)


def test_invalid():
    with pytest.raises(ValueError):
        AdaptiveEqualizer(method="unknown")
    with pytest.raises(ValueError):
        AdaptiveEqualizer().process([1,2],[1])
