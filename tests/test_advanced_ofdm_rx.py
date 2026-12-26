import numpy as np
import pytest
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.advanced_ofdm_rx import AdvancedOFDMReceiver
from adaptive_sdr.phy.transceiver_config import MODULATIONS,CODINGS

@pytest.mark.parametrize("mod",list(MODULATIONS))
@pytest.mark.parametrize("code",sorted(CODINGS))
def test_aligned(mod,code):
    x=AdvancedOFDMTransmitter().encode(b"SDR",mod,code,sequence=12)
    h,p=AdvancedOFDMReceiver().decode_aligned(x.ravel(),0.001)
    assert (h.modulation,h.coding,h.sequence,p)==(mod,code,12,b"SDR")

@pytest.mark.parametrize("cfo",[-30000,0,30000])
def test_automatic(cfo):
    x=np.r_[np.zeros(53),AdvancedOFDMTransmitter().encode(b"wireless","64QAM","ldpc").ravel()]
    x=x*0.8j*np.exp(2j*np.pi*cfo*np.arange(len(x))/4e6)
    r=AdvancedOFDMReceiver().receive(x)
    assert len(r)==1
    assert r[0].index==53 and r[0].payload==b"wireless"
    assert r[0].cfo_hz==pytest.approx(cfo,abs=1e-6)

@pytest.mark.parametrize("rate",[0.2,0.5])
def test_rate(rate):
    x=AdvancedOFDMTransmitter().encode(b"rate","QPSK","repetition",rate)
    assert AdvancedOFDMReceiver().decode_aligned(x.ravel())[1]==b"rate"

def test_truncated():
    x=AdvancedOFDMTransmitter().encode(b"SDR").ravel()
    assert AdvancedOFDMReceiver().receive(x[:-80])==[]

def test_multiple():
    t=AdvancedOFDMTransmitter()
    x=np.r_[t.encode(b"one").ravel(),np.zeros(20),t.encode(b"two",sequence=1).ravel()]
    assert [r.payload for r in AdvancedOFDMReceiver().receive(x)]==[b"one",b"two"]

def test_noise():
    rng=np.random.default_rng(8)
    assert AdvancedOFDMReceiver().receive(rng.normal(size=2000)+1j*rng.normal(size=2000))==[]
