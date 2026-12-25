import numpy as np
import pytest
from adaptive_sdr.phy.constellation import psk, qam


@pytest.mark.parametrize("factory,order", [(psk,m) for m in (2,4,8,16,32,64)] + [(qam,m) for m in (4,16,32,64,128,256,512,1024,2048,4096)])
def test_all_symbols(factory,order):
    c = factory(order)
    k = c.bits_per_symbol
    bits = ((np.arange(order)[:,None] >> np.arange(k-1,-1,-1)) & 1).astype(np.uint8).ravel()
    x = c.modulate(bits)
    np.testing.assert_array_equal(c.demodulate(x),bits)
    assert np.mean(np.abs(x)**2) == pytest.approx(1)


def test_invalid():
    with pytest.raises(ValueError):
        qam(12)
    with pytest.raises(ValueError):
        psk(4).modulate([1,2])
