import hashlib
import wave
import io
import struct
import zlib
import pytest
from adaptive_sdr.phy.multimedia_simulation import fragment,reassemble,simulate_transfer
from adaptive_sdr.phy.adaptive_link import AdaptiveLink,LinkProfile
from adaptive_sdr.phy.advanced_channel import WirelessChannel

A=LinkProfile("BPSK","repetition")
B=LinkProfile("QPSK","ldpc")
def controller():
    return AdaptiveLink([A,B],{A:[(20,1),(40,1)],B:[(20,0),(40,1)]})

def png():
    def chunk(t,d):
        return struct.pack("!I",len(d))+t+d+struct.pack("!I",zlib.crc32(t+d))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack("!IIBBBBB",1,1,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(b"\x00\xff\x00\x00"))+chunk(b"IEND",b"")

def wav():
    f=io.BytesIO()
    with wave.open(f,"wb") as w:
        w.setparams((1,2,8000,0,"NONE","not compressed"))
        w.writeframes(b"\x00\x01"*32)
    return f.getvalue()

@pytest.mark.parametrize("data",[b"",b"abc",bytes(range(256)),png(),wav()])
def test_fragments(data):
    p=fragment(data,17)
    assert reassemble(p[::-1]+p[:1])==data

@pytest.mark.parametrize("data",[png(),wav(),bytes(range(128)),b""])
def test_transfer(data):
    r=simulate_transfer(data,controller(),WirelessChannel(snr_db=40),chunk_size=64)
    assert r.recovered==data
    assert r.sha256==hashlib.sha256(data).hexdigest()
    assert r.received==r.packets

def test_switch():
    r=simulate_transfer(bytes(range(128)),controller(),chunk_size=64,snr_schedule=[20,40])
    assert r.recovered==bytes(range(128))
    assert r.profiles==(A,B)

def test_missing():
    assert reassemble(fragment(b"abc",1)[:-1]) is None

def test_corrupt():
    p=fragment(b"abc")
    with pytest.raises(ValueError): reassemble([p[0][:-1]+b"x"])

def test_mixed():
    with pytest.raises(ValueError): reassemble(fragment(b"a")+fragment(b"b"))

def test_outage():
    r=simulate_transfer(b"test",controller(),snr_schedule=[-10],max_attempts=2)
    assert r.recovered is None and r.attempts==2 and r.transmitted_samples==0

def test_invalid():
    with pytest.raises(ValueError): fragment(b"x",0)
    with pytest.raises(ValueError): simulate_transfer(b"x",controller(),max_attempts=0)
