import numpy as np
import pytest
from adaptive_sdr.phy.equalization import equalize_flat,equalize_fir


@pytest.mark.parametrize("h",[0.2+0.3j,1j,2-1j])
def test_flat_zf(h):
    x=np.array([1,-1,1j,-1j])
    np.testing.assert_allclose(equalize_flat(x*h,h),x)


def test_flat_mmse():
    np.testing.assert_allclose(equalize_flat([0.1],0.1,0.09),[0.1])


@pytest.mark.parametrize("taps",[[1],[0.7,0.2j],[0.5,0.3,-0.1j]])
def test_fir(taps):
    x=np.random.default_rng(42).choice([-1,1],64)
    np.testing.assert_allclose(equalize_fir(np.convolve(x,taps),taps),x,atol=1e-10)


def test_mmse_noise():
    rng=np.random.default_rng(42)
    x=rng.choice([-1,1],10000)
    h=0.1
    y=h*x+rng.normal(size=len(x))*0.3
    assert np.mean(abs(equalize_flat(y,h,0.09)-x)**2)<np.mean(abs(equalize_flat(y,h)-x)**2)


def test_fir_mmse():
    np.testing.assert_allclose(equalize_fir([1,2],[1],1),[0.5,1])


def test_invalid():
    with pytest.raises(ValueError):
        equalize_flat([1],0)
    with pytest.raises(ValueError):
        equalize_fir([1],[0])
