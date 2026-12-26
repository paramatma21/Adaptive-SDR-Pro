"""In-memory adaptive multimedia file transfer over simulated OFDM links."""
from dataclasses import dataclass,replace
import hashlib
import struct
import numpy as np
from .backend_transceiver import BackendReceiver
from .advanced_channel import WirelessChannel

_HEADER=struct.Struct("!4sIIQ32s")

@dataclass(frozen=True)
class TransferResult:
    recovered: bytes|None
    sha256: str
    packets: int
    received: int
    attempts: int
    transmitted_samples: int
    profiles: tuple

def fragment(payload,chunk_size=256):
    if not isinstance(payload,bytes) or type(chunk_size) is not int or not 1<=chunk_size<=1048576-_HEADER.size:
        raise ValueError("invalid payload or chunk size")
    digest=hashlib.sha256(payload).digest()
    count=max(1,(len(payload)+chunk_size-1)//chunk_size)
    return [_HEADER.pack(b"MM01",i,count,len(payload),digest)+payload[i*chunk_size:(i+1)*chunk_size] for i in range(count)]

def reassemble(packets):
    parts={}
    identity=None
    for packet in packets:
        if not isinstance(packet,bytes) or len(packet)<_HEADER.size:
            raise ValueError("invalid fragment")
        magic,index,count,length,digest=_HEADER.unpack_from(packet)
        if magic!=b"MM01" or count<1 or index>=count:
            raise ValueError("invalid fragment header")
        key=(count,length,digest)
        if identity is None:
            identity=key
        if key!=identity:
            raise ValueError("mixed transfers")
        body=packet[_HEADER.size:]
        if index in parts and parts[index]!=body:
            raise ValueError("conflicting duplicate")
        parts[index]=body
    if identity is None or len(parts)!=identity[0]:
        return None
    data=b"".join(parts[i] for i in range(identity[0]))
    if len(data)!=identity[1] or hashlib.sha256(data).digest()!=identity[2]:
        raise ValueError("file integrity failure")
    return data

def simulate_transfer(payload,controller,channel=None,chunk_size=256,max_attempts=3,snr_schedule=None,backend="cpu"):
    if type(max_attempts) is not int or max_attempts<1:
        raise ValueError("invalid attempts")
    c=channel if channel is not None else WirelessChannel(snr_db=35)
    if c.sample_rate!=controller.sample_rate:
        raise ValueError("sample rate mismatch")
    schedule=tuple(snr_schedule) if snr_schedule is not None else (c.snr_db,)
    if not schedule or any(s is None or not np.isfinite(s) for s in schedule):
        raise ValueError("finite SNR schedule required")
    packets=fragment(payload,chunk_size)
    rx=BackendReceiver(sample_rate=c.sample_rate,backend=backend)
    received=[]
    profiles=[]
    attempts=0
    samples=0
    for i,packet in enumerate(packets):
        for _ in range(max_attempts):
            snr=schedule[attempts%len(schedule)]
            trial=replace(c,snr_db=snr,seed=c.seed+attempts)
            attempts+=1
            d,x=controller.encode(packet,snr,sequence=i,backend=backend)
            if d is None:
                continue
            profiles.append(d.profile)
            x=x.ravel()
            samples+=len(x)
            y=trial.apply(x)
            clean=replace(trial,snr_db=None,interference_db=None).apply(x)
            variance=max(1e-12,float(np.mean(abs(clean)**2))*10**(-snr/10))
            frames=rx.receive(y,variance)
            match=next((f for f in frames if f.header.sequence==i and f.payload==packet),None)
            if match is not None:
                received.append(match.payload)
                break
    return TransferResult(reassemble(received),hashlib.sha256(payload).hexdigest(),len(packets),len(received),attempts,samples,tuple(profiles))
