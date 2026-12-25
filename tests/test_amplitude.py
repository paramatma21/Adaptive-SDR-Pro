import numpy as np
import pytest
from adaptive_sdr.phy.amplitude import ask, ook_modulate, ook_demodulate


@pytest.mark.parametrize("order",[2,4,8,16,32,64])
def test_ask(order):
    c = ask(order)
    k = c.bits_per_symbol
    b = ((np.arange(order)[:,None] >> np.arange(k-1,-1,-1)) & 1).ravel()
    np.testing.assert_array_equal(c.demodulate(c.modulate(b)),b)


def test_ook():
    b = np.array([0,1,1,0,1,0])
    x = ook_modulate(b)
    np.testing.assert_array_equal(ook_demodulate(x*np.exp(1j*1.2)),b)
    assert np.all(x[b==0]==0)


def test_invalid():
    with pytest.raises(ValueError):
        ask(3)
    with pytest.raises(ValueError):
        ook_modulate([2])
    with pytest.raises(ValueError):
        ook_demodulate([1],0)
