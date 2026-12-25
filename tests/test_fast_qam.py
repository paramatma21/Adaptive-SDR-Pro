import numpy as np
import pytest
from adaptive_sdr.phy.constellation import qam
from adaptive_sdr.phy.fast_qam import demodulate


@pytest.mark.parametrize("order",[4,16,32,64,128,256,512,1024,2048,4096])
def test_equivalence(order):
    rng = np.random.default_rng(42)
    c = qam(order)
    b = rng.integers(0,2,1000*c.bits_per_symbol)
    x = c.modulate(b)
    np.testing.assert_array_equal(demodulate(x,order),b)
    y = x+0.1*(rng.normal(size=len(x))+1j*rng.normal(size=len(x)))
    np.testing.assert_array_equal(demodulate(y,order),c.demodulate(y))
