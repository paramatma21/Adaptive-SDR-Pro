"""Reproducible packet-level and aligned-symbol reference benchmarks."""
from dataclasses import dataclass,asdict,replace
import numpy as np
import time
import csv
from .advanced_channel import WirelessChannel
from .backend_transceiver import BackendTransmitter,BackendReceiver
from .advanced_ofdm_rx import AdvancedOFDMReceiver
from .common_modulation import Modulation
from .papr import papr_db

def bit_error_rate(reference,received):
    a=np.asarray(reference)
    b=np.asarray(received)
    if a.shape!=b.shape or not a.size or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        raise ValueError("invalid bit arrays")
    return float(np.mean(a!=b))

def evm_rms(reference,received):
    a=np.asarray(reference,complex)
    b=np.asarray(received,complex)
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.any(a):
        raise ValueError("invalid symbol arrays")
    return float(np.sqrt(np.sum(abs(b-a)**2)/np.sum(abs(a)**2)))

@dataclass(frozen=True)
class BenchmarkResult:
    modulation: str
    coding: str
    snr_db: float|None
    packets: int
    successful: int
    per: float
    goodput_bps: float
    offered_bps: float
    processing_seconds: float
    mean_papr_db: float
    backend: str
    receiver: str
    ratio_db: float|None

def benchmark_link(modulation="QPSK",coding="repetition",channel=None,packets=10,payload_bytes=32,backend="cpu",ratio_db=None,receiver="aware",target_rate=None):
    if type(packets) is not int or packets<1 or type(payload_bytes) is not int or payload_bytes<1:
        raise ValueError("invalid benchmark size")
    if receiver not in ("aware","baseline") or (receiver=="baseline" and backend!="cpu"):
        raise ValueError("invalid receiver/backend combination")
    c=channel if channel is not None else WirelessChannel()
    tx=BackendTransmitter(backend=backend,ratio_db=ratio_db)
    rx=BackendReceiver(sample_rate=c.sample_rate,backend=backend) if receiver=="aware" else AdvancedOFDMReceiver(sample_rate=c.sample_rate)
    rng=np.random.default_rng(c.seed)
    success=0
    samples=0
    peaks=[]
    elapsed=0.
    for i in range(packets):
        payload=rng.integers(0,256,payload_bytes,dtype=np.uint8).tobytes()
        start=time.perf_counter()
        x=tx.encode(payload,modulation,coding,target_rate,sequence=i).ravel()
        elapsed+=time.perf_counter()-start
        y=replace(c,seed=c.seed+i).apply(x)
        # Nominal noise estimate from clean channel output, excluding interference.
        clean=replace(c,seed=c.seed+i,snr_db=None,interference_db=None).apply(x)
        variance=max(1e-12,float(np.mean(abs(clean)**2))*10**(-c.snr_db/10)) if c.snr_db is not None else 1e-6
        start=time.perf_counter()
        frames=rx.receive(y,variance)
        elapsed+=time.perf_counter()-start
        success+=int(any(f.header.sequence==i and f.payload==payload for f in frames))
        samples+=len(x)
        peaks.append(float(papr_db(x)))
    duration=samples/c.sample_rate
    return BenchmarkResult(modulation,coding,c.snr_db,packets,success,1-success/packets,success*payload_bytes*8/duration,packets*payload_bytes*8/duration,elapsed,float(np.mean(peaks)),backend,receiver,ratio_db)

def benchmark_symbols(modulation,snr_db,symbols=10000,seed=42):
    if type(symbols) is not int or symbols<1 or not np.isfinite(snr_db):
        raise ValueError("invalid symbol benchmark")
    m=Modulation(modulation)
    bits=np.random.default_rng(seed).integers(0,2,symbols*m.bits_per_symbol)
    x=m.modulate(bits)
    y=WirelessChannel(snr_db=snr_db,seed=seed+1).apply(x)
    return {"modulation":modulation,"snr_db":snr_db,"symbols":symbols,"ber":bit_error_rate(bits,m.hard(y).ravel()),"evm_rms":evm_rms(x,y)}

def write_results(path,results):
    rows=[asdict(r) if isinstance(r,BenchmarkResult) else dict(r) for r in results]
    if not rows:
        raise ValueError("no results")
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
