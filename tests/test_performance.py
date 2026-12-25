import numpy as np
import pytest
from adaptive_sdr.phy.performance import ber,ser,evm_rms,spectral_efficiency,awgn_trial
from adaptive_sdr.phy.constellation import psk,qam


def test_errors():
    assert ber([0,0,1,1],[1,1,1,1])==0.5
    assert ser([0,0,1,1],[1,1,1,1],2)==0.5


def test_evm():
    assert evm_rms([1,1j],[1.1,1.1j])==pytest.approx(0.1)


def test_efficiency():
    assert spectral_efficiency(6,0.25,0.75)==pytest.approx(3.6)


@pytest.mark.parametrize("factory,order",[(psk,2),(psk,4),(qam,16),(qam,64),(qam,256)])
def test_awgn_trial(factory,order):
    c = factory(order)
    low = awgn_trial(c,0,10000)
    high = awgn_trial(c,40,10000)
    assert low["ber"]>high["ber"]==0
    assert high["evm_rms"]==pytest.approx(0.01,rel=0.03)
    assert low==awgn_trial(c,0,10000)


def test_invalid():
    with pytest.raises(ValueError):
        ber([2],[0])
    with pytest.raises(ValueError):
        ser([0],[0],2)
    with pytest.raises(ValueError):
        evm_rms([0],[1])
    with pytest.raises(ValueError):
        spectral_efficiency(2,0.5,0)
