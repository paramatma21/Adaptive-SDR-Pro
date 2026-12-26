import numpy as np
import pytest
from adaptive_sdr.phy.channel_aware_rx import ChannelAwareOFDMReceiver
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.transceiver_config import MODULATIONS,CODINGS
from adaptive_sdr.phy.ofdm_framing import add_cp,remove_cp

@pytest.mark.parametrize("mod",list(MODULATIONS))
@pytest.mark.parametrize("code",sorted(CODINGS))
def test_aligned(mod,code):
    t=AdvancedOFDMTransmitter()
    x=t.encode(b"FEC",mod,code)
    h=1+.65*np.exp(-2j*np.pi*np.arange(64)*3/64)
    y=add_cp(t.ofdm.modulate(t.ofdm.demodulate(remove_cp(x,16,64))*h),16)
    assert ChannelAwareOFDMReceiver().decode_aligned(y.ravel())[1]==b"FEC"

@pytest.mark.parametrize("rate",[.2,.5])
def test_rate(rate):
    x=AdvancedOFDMTransmitter().encode(b"rate","QPSK","repetition",rate)
    assert ChannelAwareOFDMReceiver().decode_aligned(x.ravel())[1]==b"rate"

@pytest.mark.parametrize("cfo",[-30000,0,30000])
def test_automatic(cfo):
    x=np.r_[np.zeros(37),AdvancedOFDMTransmitter().encode(b"FEC","64QAM","ldpc").ravel()]
    x=x*.8j*np.exp(2j*np.pi*cfo*np.arange(len(x))/4e6)
    r=ChannelAwareOFDMReceiver().receive(x)
    assert len(r)==1 and r[0].payload==b"FEC" and r[0].index==37

def test_truncated():
    x=AdvancedOFDMTransmitter().encode(b"FEC").ravel()
    assert ChannelAwareOFDMReceiver().receive(x[:-80])==[]

def test_invalid():
    with pytest.raises(ValueError): ChannelAwareOFDMReceiver().decode_aligned([],0)
