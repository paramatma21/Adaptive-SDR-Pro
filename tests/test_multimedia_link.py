import io
import wave
import struct
import pytest
from adaptive_sdr.phy.multimedia_link import fragment,reassemble,transfer
from adaptive_sdr.phy.adaptive_link import AdaptiveLink,LinkProfile
from adaptive_sdr.phy.advanced_channel import WirelessChannel

def controller():
    p=LinkProfile("QPSK","repetition")
    return AdaptiveLink([p],{p:[(0,1),(40,1)]})

def audio():
    b=io.BytesIO()
    with wave.open(b,"wb") as w:
        w.setparams((1,2,8000,0,"NONE","not compressed"))
        w.writeframes(struct.pack("<32h",*range(32)))
    return b.getvalue()

@pytest.mark.parametrize("payload",[b"P6\n2 2\n255\n"+bytes(range(12)),audio(),bytes(range(256)),b"",b"video-container-like binary data"])
def test_transfer(payload):
    r=transfer(payload,controller(),WirelessChannel(snr_db=35),chunk_size=64)
    assert r.sha_ok and r.payload==payload
    assert r.received_packets==r.total_packets

def test_reassembly():
    p=fragment(b"abcdefgh",2)
    assert reassemble(p[::-1]+p[:1])==b"abcdefgh"
    assert reassemble(p[:-1]) is None
    assert reassemble(p[:-1]+[p[-1][:-1]+b"x"]) is None

def test_mixed():
    with pytest.raises(ValueError): reassemble(fragment(b"a")+fragment(b"b"))

def test_no_profile():
    r=transfer(b"test",controller(),snr_db=-10)
    assert not r.sha_ok and r.payload is None and r.attempts==0

def test_invalid():
    with pytest.raises(ValueError): fragment(b"x",0)
    with pytest.raises(ValueError): transfer(b"x",controller())
    with pytest.raises(ValueError): transfer(b"x",controller(),snr_db=20,max_attempts=0)
