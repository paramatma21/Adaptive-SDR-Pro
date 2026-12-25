import numpy as np
import pytest
from adaptive_sdr.phy.phase import dpsk_modulate,dpsk_demodulate,oqpsk_modulate,oqpsk_demodulate


@pytest.mark.parametrize("order",[2,4,8,16,32,64])
def test_dpsk(order):
    b = np.random.default_rng(42).integers(0,2,100*(order.bit_length()-1))
    x = dpsk_modulate(b,order)
    np.testing.assert_array_equal(dpsk_demodulate(x*np.exp(1.7j),order),b)


@pytest.mark.parametrize("sps",[2,4,8,16])
def test_oqpsk(sps):
    b = np.random.default_rng(42).integers(0,2,200)
    x = oqpsk_modulate(b,sps)
    np.testing.assert_array_equal(oqpsk_demodulate(x,sps),b)
    d = np.diff(x)
    assert not np.any((np.abs(d.real)>1e-9)&(np.abs(d.imag)>1e-9))


def test_invalid():
    with pytest.raises(ValueError):
        oqpsk_modulate([1])
    with pytest.raises(ValueError):
        oqpsk_demodulate([1],3)
    with pytest.raises(ValueError):
        dpsk_demodulate([])
