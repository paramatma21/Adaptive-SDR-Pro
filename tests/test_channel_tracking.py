import numpy as np
import pytest
from adaptive_sdr.phy.channel_tracking import ChannelTracker
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.ofdm_framing import add_cp,remove_cp
from adaptive_sdr.phy.common_modulation import Modulation

@pytest.mark.parametrize("mod",["BPSK","QPSK","16QAM","64QAM","256QAM","1024QAM"])
@pytest.mark.parametrize("phase",[0,0.7,-1.2])
def test_tracking(mod,phase):
    t=AdvancedOFDMTransmitter()
    tracker=ChannelTracker()
    m=Modulation(mod)
    bits=np.random.default_rng(4).integers(0,2,120*m.bits_per_symbol)
    blocks=t.symbols(bits,mod)
    # Static frequency selective channel followed by per-symbol complex gain.
    h=1+0.3*np.exp(-2j*np.pi*np.arange(64)*3/64)
    def channel(x):
        return add_cp(t.ofdm.modulate(t.ofdm.demodulate(remove_cp(x,16,64))*h),16)
    tracker.train(channel(t.training()[1]))
    gain=np.array([0.7,1.3])*np.exp(1j*np.array([phase,phase+0.2]))
    data,g,res=tracker.track(channel(blocks)*gain[:,None])
    np.testing.assert_allclose(g,gain,atol=1e-12)
    np.testing.assert_allclose(res,0,atol=1e-12)
    np.testing.assert_array_equal(m.hard(data).ravel(),bits)

def test_untrained():
    with pytest.raises(ValueError): ChannelTracker().track(np.zeros(80))

def test_weak_pilots():
    t=ChannelTracker()
    t.train(np.zeros(80))
    with pytest.raises(ValueError): t.track(np.zeros(80))

def test_invalid():
    t=ChannelTracker()
    with pytest.raises(ValueError): t.train(np.zeros(79))
    with pytest.raises(ValueError): t.train(np.zeros((2,80)))
    with pytest.raises(ValueError): ChannelTracker(min_gain=0)

@pytest.mark.parametrize("n,cp",[(16,0),(32,8),(128,32)])
def test_sizes(n,cp):
    t=AdvancedOFDMTransmitter(n,cp)
    tracker=ChannelTracker(n,cp)
    tracker.train(t.training()[1])
    x=t.symbols(np.zeros(len(t.data_bins),dtype=np.uint8),"BPSK")
    data,g,res=tracker.track(x)
    np.testing.assert_allclose(data,1,atol=1e-12)
    np.testing.assert_allclose(g,1,atol=1e-12)
