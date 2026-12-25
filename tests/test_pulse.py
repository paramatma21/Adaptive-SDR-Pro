import numpy as np
import pytest
from adaptive_sdr.phy.pulse import rrc,shape,recover
from adaptive_sdr.phy.constellation import psk,qam


@pytest.mark.parametrize("sps",[2,4,8])
@pytest.mark.parametrize("a",[0,0.25,0.35,1])
def test_rrc(sps,a):
    h = rrc(sps,a)
    assert len(h)==12*sps+1
    assert np.isfinite(h).all()
    np.testing.assert_allclose(h,h[::-1])
    assert np.sum(h*h)==pytest.approx(1)


@pytest.mark.parametrize("factory,order",[(psk,2),(psk,4),(qam,16),(qam,64),(qam,256)])
def test_recovery(factory,order):
    c = factory(order)
    b = np.random.default_rng(42).integers(0,2,256*c.bits_per_symbol)
    x = c.modulate(b)
    y = recover(shape(x,4,0.35,24),4,0.35,24)
    assert len(y)==len(x)
    np.testing.assert_array_equal(c.demodulate(y),b)


def test_invalid():
    with pytest.raises(ValueError):
        rrc(1)
    with pytest.raises(ValueError):
        rrc(4,1.5)
    with pytest.raises(ValueError):
        recover([1])
