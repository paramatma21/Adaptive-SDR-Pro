import numpy as np
import pytest
from adaptive_sdr.phy.frame_detection import FrameDetector
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter

@pytest.mark.parametrize("offset",[0,1,73,500])
@pytest.mark.parametrize("gain",[0.1,1,3j])
def test_offset(offset,gain):
    t=AdvancedOFDMTransmitter()
    x=t.encode(b"SDR").ravel()*gain
    d=FrameDetector().detect(np.r_[np.zeros(offset),x,np.zeros(20)])
    assert [a.index for a in d]==[offset]
    assert d[0].score==pytest.approx(1)

@pytest.mark.parametrize("n,cp",[(16,0),(32,8),(128,32)])
def test_sizes(n,cp):
    x=AdvancedOFDMTransmitter(n,cp).training().ravel()
    assert FrameDetector(n,cp).detect(x)[0].index==0

def test_multiple():
    x=AdvancedOFDMTransmitter().encode(b"SDR").ravel()
    y=np.r_[np.zeros(11),x,np.zeros(37),x]
    assert [d.index for d in FrameDetector().detect(y)]==[11,11+len(x)+37]

def test_noise():
    rng=np.random.default_rng(5)
    x=rng.normal(size=4096)+1j*rng.normal(size=4096)
    assert FrameDetector().detect(x)==[]

def test_noisy_frame():
    rng=np.random.default_rng(6)
    x=np.r_[np.zeros(97),AdvancedOFDMTransmitter().encode(b"SDR").ravel()]
    x=x+0.05*(rng.normal(size=len(x))+1j*rng.normal(size=len(x)))
    assert [d.index for d in FrameDetector().detect(x)]==[97]

def test_empty():
    d=FrameDetector()
    assert d.detect([])==d.detect(np.zeros(1000))==d.detect(np.zeros(10))==[]

@pytest.mark.parametrize("threshold",[0,-1,1.1,float("nan")])
def test_threshold(threshold):
    with pytest.raises(ValueError): FrameDetector(threshold=threshold)

def test_invalid():
    with pytest.raises(ValueError): FrameDetector().detect([np.nan])
    with pytest.raises(ValueError): FrameDetector().detect([[1,2]])
