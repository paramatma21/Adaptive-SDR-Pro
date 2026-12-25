import numpy as np
import pytest
from adaptive_sdr.phy.agc import normalize_rms,AutomaticGainControl


@pytest.mark.parametrize("amplitude",[0.01,0.1,1,10])
def test_convergence(amplitude):
    x=amplitude*np.exp(1j*np.arange(3000)*0.1)
    agc=AutomaticGainControl()
    y=agc.process(x)
    np.testing.assert_allclose(np.abs(y[-100:]),0.5,atol=1e-6)
    np.testing.assert_allclose(np.angle(y/x),0,atol=1e-12)


def test_streaming():
    x=np.r_[np.ones(500)*0.1,np.ones(500)*2]
    y=AutomaticGainControl().process(x)
    a=AutomaticGainControl()
    z=np.concatenate([a.process(v) for v in np.array_split(x,13)])
    np.testing.assert_allclose(y,z)


def test_silence():
    a=AutomaticGainControl(max_gain=10)
    np.testing.assert_array_equal(a.process(np.zeros(3000)),0)
    assert a.gain<=10


def test_normalize():
    x=np.array([1+1j,2-1j])
    assert np.sqrt(np.mean(abs(normalize_rms(x,0.5))**2))==pytest.approx(0.5)
    np.testing.assert_array_equal(normalize_rms([0,0]),0)


def test_invalid():
    with pytest.raises(ValueError):
        AutomaticGainControl(attack=0)
    with pytest.raises(ValueError):
        normalize_rms([1],0)
