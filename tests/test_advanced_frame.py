import pytest
from adaptive_sdr.phy.advanced_frame import FrameHeader,encode_frame,decode_frame,HEADER_SIZE,MODES,CODES

@pytest.mark.parametrize("mod",MODES)
@pytest.mark.parametrize("wave",["single_carrier","ofdm"])
def test_roundtrip(mod,wave):
    p=b"multimedia"
    h=FrameHeader(mod,"ldpc",123,len(p),4,8,wave)
    assert decode_frame(encode_frame(h,p))==(h,p)

@pytest.mark.parametrize("code",CODES)
def test_coding_identifier(code):
    h=FrameHeader("QPSK",code,0,0,8,8)
    assert FrameHeader.decode(h.encode())==h

@pytest.mark.parametrize("position",[0,4,8,HEADER_SIZE-1,HEADER_SIZE,HEADER_SIZE+3])
def test_corruption(position):
    h=FrameHeader("QPSK","ldpc",1,4,4,8)
    f=bytearray(encode_frame(h,b"test"))
    f[position]^=1
    with pytest.raises(ValueError): decode_frame(bytes(f))

@pytest.mark.parametrize("extra",[-1,1])
def test_length(extra):
    h=FrameHeader("QPSK","ldpc",1,4,4,8)
    f=encode_frame(h,b"test")
    with pytest.raises(ValueError): decode_frame(f[:-1] if extra<0 else f+b"x")

@pytest.mark.parametrize("changes",[{"sequence":-1},{"payload_length":1048577},{"coded_bits":2},{"modulation":"bad"},{"coding":"bad"},{"waveform":"bad"}])
def test_invalid(changes):
    args=dict(modulation="QPSK",coding="ldpc",sequence=1,payload_length=4,information_bits=4,coded_bits=8)
    args.update(changes)
    with pytest.raises(ValueError): FrameHeader(**args)

def test_payload_mismatch():
    h=FrameHeader("QPSK","ldpc",1,4,4,8)
    with pytest.raises(ValueError): encode_frame(h,b"x")
