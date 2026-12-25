import pytest
from adaptive_sdr.phy.reed_solomon import ReedSolomon,ReedSolomonError

@pytest.mark.parametrize("parity",[8,16,32,64])
def test_roundtrip(parity):
    r=ReedSolomon(parity)
    x=bytes(range(r.max_payload))
    y=r.encode(x)
    assert len(y)==255
    assert r.decode(y)==(x,0)

@pytest.mark.parametrize("parity",[8,16,32])
def test_burst(parity):
    r=ReedSolomon(parity)
    x=bytes(range(100))
    y=bytearray(r.encode(x))
    for i in range(parity//2):
        y[10+i]^=255
    assert r.decode(y)==(x,parity//2)

def test_erasures():
    r=ReedSolomon(16)
    x=b"multimedia data"
    y=bytearray(r.encode(x))
    for i in range(16):
        y[i]^=123
    assert r.decode(y,range(16))[0]==x

def test_invalid():
    r=ReedSolomon()
    with pytest.raises(ValueError):
        r.encode(b"")
    with pytest.raises(ValueError):
        r.decode(b"x")
    with pytest.raises(ValueError):
        r.decode(r.encode(b"x"),[99])
