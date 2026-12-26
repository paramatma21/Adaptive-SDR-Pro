import numpy as np
import pytest
from adaptive_sdr.phy.ofdm import OFDM
from adaptive_sdr.phy.ofdm_framing import add_cp,remove_cp
from adaptive_sdr.phy.ofdm_equalization import estimate_ls,interpolate_channel,equalize_zf,equalize_mmse

@pytest.mark.parametrize("gain",[1,0.3,1j,0.2+0.4j])
def test_ls_zf(gain):
    x=np.array([1+1j,-1+1j,1-1j])
    h=estimate_ls(x*gain,x)
    np.testing.assert_allclose(h,gain)
    np.testing.assert_allclose(equalize_zf(x*gain,h),x)

@pytest.mark.parametrize("batch",[False,True])
def test_interpolation(batch):
    p=np.array([4,-4,0])
    t=np.arange(-5,6)
    h=1+p*(0.1+0.2j)
    if batch:
        h=np.stack([h,2*h])
    expected=1+np.clip(t,-4,4)*(0.1+0.2j)
    if batch:
        expected=np.stack([expected,2*expected])
    np.testing.assert_allclose(interpolate_channel(p,h,t),expected)

@pytest.mark.parametrize("noise",[0,0.01,0.1,1])
def test_mmse(noise):
    h=np.array([0,0.1,1,1j])
    y=h*(1+1j)
    z=equalize_mmse(y,h,noise)
    expected=np.zeros(4,complex)
    expected[1:]=(1+1j)*abs(h[1:])**2/(abs(h[1:])**2+noise)
    np.testing.assert_allclose(z,expected)

def test_deep_fade():
    np.testing.assert_array_equal(equalize_zf([1,1],[0,1e-10]),[0,0])

def test_mmse_noise():
    rng=np.random.default_rng(42)
    x=(2*rng.integers(0,2,10000)-1).astype(complex)
    h=0.1
    y=h*x+np.sqrt(0.1/2)*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
    assert np.mean(abs(equalize_mmse(y,h,0.1)-x)**2)<np.mean(abs(equalize_zf(y,h)-x)**2)

@pytest.mark.parametrize("taps",[[1,0.2j,0.3],[0.8,0.1,-0.2j,0.1]])
def test_ofdm_multipath(taps):
    rng=np.random.default_rng(42)
    m=OFDM(64)
    p=np.ones(64,complex)
    x=rng.normal(size=64)+1j*rng.normal(size=64)
    def channel(v):
        y=np.convolve(add_cp(m.modulate(v),8),taps)[:72]
        return m.demodulate(remove_cp(y,8,64))
    h=estimate_ls(channel(p),p)
    np.testing.assert_allclose(equalize_zf(channel(x),h),x,atol=1e-12)

def test_invalid():
    with pytest.raises(ValueError):
        estimate_ls([1],[0])
    with pytest.raises(ValueError):
        interpolate_channel([1,1],[1,2],[1])
    with pytest.raises(ValueError):
        equalize_zf([1],[1],0)
    with pytest.raises(ValueError):
        equalize_mmse([1],[1],-1)
