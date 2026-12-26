import numpy as np
import pytest
from adaptive_sdr.phy.coded_ofdm import CodedOFDM

@pytest.mark.parametrize("order",[2,4,16,64,256])
@pytest.mark.parametrize("length",[0,17,129])
def test_roundtrip(order,length):
    p=np.random.default_rng(42).bytes(length)
    m=CodedOFDM(order=order)
    assert m.decode(m.encode(p),length)==(p,True)

@pytest.mark.parametrize("order",[2,4,16,64,256])
def test_multipath(order):
    p=b"adaptive SDR coded OFDM"
    m=CodedOFDM(order=order)
    x=m.encode(p)
    y=np.convolve(x.ravel(),[1,0.2j,0.1])[:x.size].reshape(x.shape)
    assert m.decode(y,len(p))==(p,True)

@pytest.mark.parametrize("order",[2,4,16])
def test_awgn(order):
    p=b"test payload"*10
    m=CodedOFDM(order=order)
    x=m.encode(p)
    rng=np.random.default_rng(9)
    y=x+0.005*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
    assert m.decode(y,len(p))==(p,True)

def test_crc_failure():
    m=CodedOFDM(order=2)
    x=m.encode(b"hello")
    x[1:]=0
    assert not m.decode(x,5)[1]

def test_invalid():
    with pytest.raises(ValueError):
        CodedOFDM(order=8)
    with pytest.raises(ValueError):
        CodedOFDM(repetition=2)
    with pytest.raises(ValueError):
        CodedOFDM().decode(np.zeros((1,80)),10)
