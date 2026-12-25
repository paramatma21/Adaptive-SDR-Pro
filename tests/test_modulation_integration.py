"""Aligned waveform integration tests; no RF hardware required."""
import numpy as np
import pytest
from adaptive_sdr.phy.constellation import psk,qam
from adaptive_sdr.phy.pulse import shape,recover
from adaptive_sdr.phy.channel import awgn,frequency_offset,fading,multipath
from adaptive_sdr.phy.performance import ber,evm_rms


@pytest.mark.parametrize("factory,order",[(psk,2),(psk,4),(psk,8),(qam,16),(qam,32),(qam,64),(qam,128),(qam,256),(qam,512),(qam,1024),(qam,2048),(qam,4096)])
def test_waveform(factory,order):
    c = factory(order)
    b = np.random.default_rng(42).integers(0,2,512*c.bits_per_symbol)
    x = c.modulate(b)
    wave = shape(x,4,0.35,96)
    y = recover(awgn(wave,65,42),4,0.35,96)
    assert ber(b,c.demodulate(y))==0
    assert evm_rms(x,y)<0.005


def test_known_channel_compensation():
    c = qam(64)
    b = np.random.default_rng(42).integers(0,2,600)
    x = c.modulate(b)
    wave = shape(x,4,0.35,24)
    y,h = fading(wave,10,42)
    y = frequency_offset(y,4e6,1500,0.4)
    corrected = frequency_offset(y,4e6,-1500,-0.4)/h
    assert ber(b,c.demodulate(recover(corrected,4,0.35,24)))==0


def test_multipath_identity():
    x = np.array([1+1j,-1j,2])
    np.testing.assert_allclose(multipath(x,[1]),x)
