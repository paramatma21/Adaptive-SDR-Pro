import numpy as np
import pytest
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.phy.backend_transceiver import BackendTransmitter,BackendReceiver

def test_identity():
    x=np.array([1,2j,3])
    np.testing.assert_array_equal(WirelessChannel().apply(x),x)

@pytest.mark.parametrize("snr",[0,10,20,30])
def test_awgn(snr):
    x=np.ones(100000,complex)
    y=WirelessChannel(snr_db=snr).apply(x)
    assert 10*np.log10(1/np.mean(abs(y-x)**2))==pytest.approx(snr,abs=.15)

def test_multipath():
    x=np.array([1,2,3])
    np.testing.assert_allclose(WirelessChannel(taps=(1,.5j),delays=(0,2)).apply(x),np.convolve(x,[1,0,.5j]))

def test_cfo():
    x=np.ones(100)
    np.testing.assert_allclose(WirelessChannel(cfo_hz=20000).apply(x),np.exp(2j*np.pi*20000*np.arange(100)/4e6))

@pytest.mark.parametrize("mode",["rayleigh","rician"])
def test_fading(mode):
    x=np.ones(2000)
    c=WirelessChannel(fading=mode,doppler_hz=10000)
    y=c.apply(x)
    np.testing.assert_array_equal(y,c.apply(x))
    assert np.std(abs(y))>.01
    assert not np.array_equal(y,WirelessChannel(fading=mode,doppler_hz=10000,seed=43).apply(x))

def test_interference():
    x=np.ones(1000)
    y=WirelessChannel(interference_db=-20).apply(x)
    assert np.mean(abs(y-x)**2)==pytest.approx(.01)

@pytest.mark.parametrize("mod",["BPSK","QPSK","16QAM"])
def test_transceiver(mod):
    x=BackendTransmitter().encode(b"channel",mod,"repetition").ravel()
    y=WirelessChannel(snr_db=35,cfo_hz=12000,taps=(1,.1),delays=(0,2)).apply(np.r_[np.zeros(40),x])
    r=BackendReceiver().receive(y)
    assert len(r)==1 and r[0].payload==b"channel"

@pytest.mark.parametrize("kwargs",[{"sample_rate":0},{"fading":"bad"},{"rician_k":-1},{"taps":()},{"delays":(-1,)},{"snr_db":np.nan},{"seed":-1}])
def test_invalid(kwargs):
    with pytest.raises(ValueError): WirelessChannel(**kwargs)

def test_empty():
    assert WirelessChannel().apply([]).size==0
