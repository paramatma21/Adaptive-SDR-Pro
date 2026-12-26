"""Reference adaptive file transfer over simulated OFDM packets."""
from dataclasses import dataclass
import hashlib
import struct
import numpy as np
from dataclasses import replace
from .backend_transceiver import BackendReceiver
from .advanced_channel import WirelessChannel

_HEADER=struct.Struct("!II32s")

@dataclass(frozen=True)
class TransferResult:
    payload: bytes|None
    total_packets: int
    received_packets: int
    attempts: int
    sha_ok: bool
    profiles: tuple

def fragment(payload,chunk_size=256):
    if not isinstance(payload,bytes) or type(chunk_size) is not int or not 1<=chunk_size<=1048576-_HEADER.size:
        raise ValueError("invalid payload or chunk size")
    count=max(1,(len(payload)+chunk_size-1)//chunk_size)
    digest=hashlib.sha256(payload).digest()
    return [_HEADER.pack(i,count,digest)+payload[i*chunk_size:(i+1)*chunk_size] for i in range(count)]

def reassemble(packets):
    parts={}
    identity=None
    for packet in packets:
        if len(packet)<_HEADER.size:
            raise ValueError("short fragment")
        i,n,digest=_HEADER.unpack_from(packet)
        if not n or i>=n:
            raise ValueError("invalid fragment")
        if identity is None:
            identity=(n,digest)
        if identity!=(n,digest):
            raise ValueError("mixed transfers")
        body=packet[_HEADER.size:]
        if i in parts and parts[i]!=body:
            raise ValueError("conflicting fragment")
        parts[i]=body
    if identity is None or len(parts)!=identity[0]:
        return None
    payload=b"".join(parts[i] for i in range(identity[0]))
    return payload if hashlib.sha256(payload).digest()==identity[1] else None

def transfer(payload,controller,channel=None,chunk_size=256,max_attempts=3,snr_db=None,backend="cpu"):
    if type(max_attempts) is not int or max_attempts<1:
        raise ValueError("invalid retry count")
    c=channel if channel is not None else WirelessChannel()
    estimate=snr_db if snr_db is not None else c.snr_db
    if estimate is None or not np.isfinite(estimate):
        raise ValueError("finite SNR estimate required")
    if controller.sample_rate!=c.sample_rate:
        raise ValueError("sample rate mismatch")
    packets=fragment(payload,chunk_size)
    rx=BackendReceiver(sample_rate=c.sample_rate,backend=backend)
    received=[]
    profiles=[]
    attempts=0
    for i,packet in enumerate(packets):
        for _ in range(max_attempts):
            d,x=controller.encode(packet,estimate,sequence=i,backend=backend)
            if d is None:
                break
            profiles.append(d.profile)
            cc=replace(c,seed=c.seed+attempts)
            attempts+=1
            x=x.ravel()
            y=cc.apply(x)
            clean=replace(cc,snr_db=None,interference_db=None).apply(x)
            variance=max(1e-12,float(np.mean(abs(clean)**2))*10**(-cc.snr_db/10)) if cc.snr_db is not None else 1e-6
            frames=rx.receive(y,variance)
            match=next((f for f in frames if f.header.sequence==i and f.payload==packet),None)
            if match is not None:
                received.append(match.payload)
                break
    recovered=reassemble(received)
    return TransferResult(recovered,len(packets),len(received),attempts,recovered is not None,tuple(profiles))
