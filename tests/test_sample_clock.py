import numpy as np
import pytest
from adaptive_sdr.phy.sample_clock import estimate_clock_ppm,ClockResampler


@pytest.mark.parametrize("ppm",[-100,-20,0,20,100])
def test_estimate(ppm):
    x=np.arange(10)*100000
    assert estimate_clock_ppm(x,37+x*(1+ppm*1e-6))==pytest.approx(ppm,abs=1e-7)


@pytest.mark.parametrize("ppm",[-100,0,100])
def test_resample(ppm):
    x=np.arange(10000)/(1+ppm*1e-6)
    y=ClockResampler(ppm).process(x)
    np.testing.assert_allclose(y,np.arange(len(y)),atol=1e-8)
    loop=ClockResampler(ppm)
    z=np.concatenate([loop.process(v) for v in np.array_split(x,19)])
    np.testing.assert_allclose(z,y,atol=1e-8)


def test_invalid():
    with pytest.raises(ValueError):
        estimate_clock_ppm([1,1],[1,2])
    with pytest.raises(ValueError):
        ClockResampler(float("nan"))
