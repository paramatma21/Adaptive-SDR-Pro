import pytest
from adaptive_sdr.phy.crc import checksum,append_crc,verify_crc

@pytest.mark.parametrize("mode,expected",[("CRC-8",0xf4),("CRC-16",0x29b1),("CRC-24",0x21cf02),("CRC-32",0xcbf43926)])
def test_standard(mode,expected):
    assert checksum(b"123456789",mode)==expected

@pytest.mark.parametrize("mode",["CRC-8","CRC-16","CRC-24","CRC-32"])
def test_frame(mode):
    for payload in (b"",b"hello",bytes(range(256))):
        frame=append_crc(payload,mode)
        assert verify_crc(frame,mode)
        bad=bytearray(frame)
        bad[0]^=1
        assert not verify_crc(bad,mode)
    assert not verify_crc(b"",mode)

def test_invalid():
    with pytest.raises(ValueError):
        checksum(b"test","unknown")
    with pytest.raises(TypeError):
        checksum("test")
