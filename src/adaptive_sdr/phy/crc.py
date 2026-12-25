"""Byte-oriented CRC reference implementations."""
import zlib

# width, polynomial, initial value, final XOR (non-reflected)
PARAMETERS={"CRC-8":(8,0x07,0,0),"CRC-16":(16,0x1021,0xffff,0),"CRC-24":(24,0x864cfb,0xb704ce,0)}

def checksum(data,algorithm="CRC-32"):
    """CRC-8/SMBUS, CRC-16/IBM-3740, CRC-24/OPENPGP, CRC-32/ISO-HDLC."""
    if not isinstance(data,(bytes,bytearray,memoryview)):
        raise TypeError("bytes required")
    if algorithm=="CRC-32":
        return zlib.crc32(data)&0xffffffff
    if algorithm not in PARAMETERS:
        raise ValueError("unknown CRC")
    width,poly,reg,xor=PARAMETERS[algorithm]
    mask=(1<<width)-1
    for b in bytes(data):
        reg^=b<<(width-8)
        for _ in range(8):
            reg=((reg<<1)^ (poly if reg&(1<<(width-1)) else 0))&mask
    return reg^xor

def append_crc(data,algorithm="CRC-32"):
    value=checksum(data,algorithm)
    width=32 if algorithm=="CRC-32" else PARAMETERS[algorithm][0]
    return bytes(data)+value.to_bytes(width//8,"big")

def verify_crc(frame,algorithm="CRC-32"):
    if algorithm!="CRC-32" and algorithm not in PARAMETERS:
        raise ValueError("unknown CRC")
    n=4 if algorithm=="CRC-32" else PARAMETERS[algorithm][0]//8
    if len(frame)<n:
        return False
    return append_crc(frame[:-n],algorithm)==bytes(frame)
