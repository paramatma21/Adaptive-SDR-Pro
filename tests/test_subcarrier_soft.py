import numpy as np
import pytest
from adaptive_sdr.phy.subcarrier_soft import subcarrier_llr,ChannelAwareDemapper
from adaptive_sdr.phy.common_modulation import Modulation
from adaptive_sdr.phy.transceiver_config import MODULATIONS
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.channel_tracking import ChannelTracker

@pytest.mark.parametrize("mod",list(MODULATIONS))
def test_equivalence(mod):
    m=Modulation(mod)
    x=m.constellation
    h=np.linspace(.1,2,len(x))*np.exp(.7j)
    a=subcarrier_llr(x*h,h,.03,mod,17)
    np.testing.assert_allclose(a,m.soft(x,.03)*abs(h[:,None])**2,atol=1e-10)
    np.testing.assert_array_equal(a<0,m.labels)

def test_confidence():
    a=subcarrier_llr([1,.1,0],[1,.1,0],.1,"BPSK")
    np.testing.assert_allclose(a.ravel(),[40,.4,0])

def test_noise():
    a=subcarrier_llr([1,1],1,[.1,1],"BPSK")
    np.testing.assert_allclose(a.ravel(),[40,4])

@pytest.mark.parametrize("mod",["QPSK","64QAM","1024QAM"])
def test_tracker(mod):
    t=AdvancedOFDMTransmitter()
    tr=ChannelTracker()
    tr.train(t.training()[1]*.5j)
    m=Modulation(mod)
    b=np.random.default_rng(7).integers(0,2,60*m.bits_per_symbol)
    x=t.symbols(b,mod)*.8j
    a=ChannelAwareDemapper(tr).soft(x,mod,.01)
    np.testing.assert_array_equal((a<0).ravel(),b)

@pytest.mark.parametrize("v",[0,-1,np.nan])
def test_invalid(v):
    with pytest.raises(ValueError): subcarrier_llr(1,1,v,"BPSK")
