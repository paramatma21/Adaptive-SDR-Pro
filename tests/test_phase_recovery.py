import numpy as np
import pytest
from adaptive_sdr.phy.phase_recovery import estimate_phase,CarrierLoop,CostasLoop
from adaptive_sdr.phy.constellation import psk


@pytest.mark.parametrize("phase",[-2.5,0,1.7])
def test_pilot(phase):
    p = np.array([1,1j,-1,-1j])
    assert estimate_phase(p*np.exp(1j*phase),p)==pytest.approx(phase)


@pytest.mark.parametrize("order",[2,4,8,16])
def test_tracking(order):
    c = psk(order)
    b = np.random.default_rng(42).integers(0,2,2000*c.bits_per_symbol)
    x = c.modulate(b)
    y = x*np.exp(1j*(0.05+0.002*np.arange(len(x))))
    loop = CarrierLoop(order)
    z = loop.process(y)
    np.testing.assert_allclose(z[-500:],x[-500:],atol=1e-5)
    other = CarrierLoop(order)
    np.testing.assert_allclose(np.r_[other.process(y[:333]),other.process(y[333:])],z)


@pytest.mark.parametrize("order",[2,4])
def test_costas(order):
    x = np.ones(1000,dtype=complex)
    y = CostasLoop(order).process(x*np.exp(0.2j))
    assert abs(y[-1]-1)<1e-6


def test_invalid():
    with pytest.raises(ValueError):
        CostasLoop(8)
    with pytest.raises(ValueError):
        estimate_phase([0],[1])
