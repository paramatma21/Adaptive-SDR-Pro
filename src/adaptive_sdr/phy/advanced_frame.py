"""Versioned reference frame serialization, independent of PHY transport."""
from dataclasses import dataclass
import struct
import zlib

MODES=("BPSK","QPSK","8PSK","16QAM","32QAM","64QAM","128QAM","256QAM","512QAM","1024QAM")
CODES=("none","repetition","hamming","bch","convolutional","reed_solomon","turbo","ldpc","polar")
MAGIC=b"ASDR"
VERSION=1
_HEADER=struct.Struct("!4sBBBBIIHH")
HEADER_SIZE=_HEADER.size+4
MAX_PAYLOAD=1048576

def _crc(data):
    return struct.pack("!I",zlib.crc32(data)&0xffffffff)

@dataclass(frozen=True)
class FrameHeader:
    modulation: str
    coding: str
    sequence: int
    payload_length: int
    information_bits: int
    coded_bits: int
    waveform: str="ofdm"

    def __post_init__(self):
        if self.modulation not in MODES or self.coding not in CODES or self.waveform not in ("single_carrier","ofdm"):
            raise ValueError("unknown profile")
        for value,lo,hi in ((self.sequence,0,2**32-1),(self.payload_length,0,MAX_PAYLOAD),(self.information_bits,1,65535),(self.coded_bits,1,65535)):
            if type(value) is not int or not lo<=value<=hi:
                raise ValueError("invalid header field")
        if self.coded_bits<self.information_bits:
            raise ValueError("invalid coding rate")

    def encode(self):
        raw=_HEADER.pack(MAGIC,VERSION,MODES.index(self.modulation),CODES.index(self.coding),int(self.waveform=="ofdm"),self.sequence,self.payload_length,self.information_bits,self.coded_bits)
        return raw+_crc(raw)

    @classmethod
    def decode(cls,data):
        if len(data)!=HEADER_SIZE or _crc(data[:-4])!=data[-4:]:
            raise ValueError("invalid header length or CRC")
        magic,version,mod,code,wave,seq,length,k,n=_HEADER.unpack(data[:-4])
        if magic!=MAGIC or version!=VERSION or mod>=len(MODES) or code>=len(CODES) or wave>1:
            raise ValueError("unsupported frame header")
        return cls(MODES[mod],CODES[code],seq,length,k,n,("single_carrier","ofdm")[wave])

def encode_frame(header,payload):
    if not isinstance(payload,bytes) or len(payload)!=header.payload_length:
        raise ValueError("payload length mismatch")
    return header.encode()+payload+_crc(payload)

def decode_frame(frame):
    header=FrameHeader.decode(frame[:HEADER_SIZE])
    if len(frame)!=HEADER_SIZE+header.payload_length+4:
        raise ValueError("frame length mismatch")
    payload=frame[HEADER_SIZE:-4]
    if _crc(payload)!=frame[-4:]:
        raise ValueError("payload CRC mismatch")
    return header,payload
