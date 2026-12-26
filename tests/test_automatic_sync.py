import numpy as np
import pytest
from adaptive_sdr.phy.automatic_sync import AutomaticSync
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter

@pytest.mark.parametrize("offset",[0,37,211])
@pytest.mark.parametrize("cfo",[-50000,-12000,0,18000,50000])
def test_sync(offset,cfo):
    fs=4e6
    x=AdvancedOFDMTransmitter().encode(b"SDR").ravel()
    y=np.r_[np.zeros(offset),x]
    y=y*np.exp(2j*np.pi*cfo*np.arange(len(y))/fs)
    s=AutomaticSync()
    d=s.detect(y)
    assert [a.index for a in d]==[offset]
    assert d[0].cfo_hz==pytest.approx(cfo,abs=1e-6)
    z=s.correct(y,d[0])
    np.testing.assert_allclose(z,x*np.exp(2j*np.pi*cfo*offset/fs),atol=1e-9)

def test_noise():
    rng=np.random.default_rng(4)
    assert AutomaticSync().detect(rng.normal(size=2048)+1j*rng.normal(size=2048))==[]

def test_noisy_sync():
    rng=np.random.default_rng(7)
    x=np.r_[np.zeros(41),AdvancedOFDMTransmitter().encode(b"SDR").ravel()]
    y=x*np.exp(2j*np.pi*21000*np.arange(len(x))/4e6)
    y+=0.02*(rng.normal(size=len(y))+1j*rng.normal(size=len(y)))
    d=AutomaticSync().detect(y)
    assert [a.index for a in d]==[41]
    assert d[0].cfo_hz==pytest.approx(21000,abs=1000)

def test_empty():
    assert AutomaticSync().detect([])==[]

@pytest.mark.parametrize("fs",[0,-1,float("nan")])
def test_invalid_rate(fs):
    with pytest.raises(ValueError): AutomaticSync(sample_rate=fs)
