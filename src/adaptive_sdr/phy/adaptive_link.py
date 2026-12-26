"""Measured-profile adaptive OFDM selection with optional probability predictor."""
from dataclasses import dataclass
import numpy as np
from .backend_transceiver import BackendTransmitter
from .bit_pipeline import BitPipeline
from .common_modulation import Modulation
from .advanced_frame import HEADER_SIZE
from .link_benchmark import benchmark_link
from .advanced_channel import WirelessChannel

@dataclass(frozen=True)
class LinkProfile:
    modulation: str
    coding: str
    target_rate: float|None=None

    def __post_init__(self):
        Modulation(self.modulation)
        BitPipeline(self.coding,self.target_rate)

@dataclass(frozen=True)
class LinkDecision:
    profile: LinkProfile
    probability: float
    expected_goodput: float

class AdaptiveLink:
    def __init__(self,profiles,table,target_success=.9,sample_rate=4e6,predictor=None):
        self.profiles=tuple(profiles)
        if not self.profiles or len(set(self.profiles))!=len(self.profiles):
            raise ValueError("invalid profiles")
        if not np.isfinite(target_success) or not 0<target_success<=1 or not np.isfinite(sample_rate) or sample_rate<=0:
            raise ValueError("invalid target or sample rate")
        self.target_success=target_success
        self.sample_rate=sample_rate
        self.predictor=predictor
        self.table={}
        for p in self.profiles:
            rows=sorted(table.get(p,()))
            a=np.asarray(rows,float)
            if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0) or np.any((a[:,1]<0)|(a[:,1]>1)):
                raise ValueError("invalid calibration table")
            self.table[p]=a

    def select(self,snr_db,payload_bytes):
        if not np.isfinite(snr_db) or type(payload_bytes) is not int or not 0<payload_bytes<=1048576:
            raise ValueError("invalid link input")
        decisions=[]
        for p in self.profiles:
            a=self.table[p]
            if self.predictor is None:
                prob=float(np.interp(snr_db,a[:,0],a[:,1],left=0))
            else:
                prob=float(self.predictor(p,snr_db,payload_bytes))
            if not np.isfinite(prob) or not 0<=prob<=1:
                raise ValueError("invalid predicted probability")
            if prob<self.target_success:
                continue
            pipeline=BitPipeline(p.coding,p.target_rate)
            count=pipeline.encoded_length((payload_bytes+4)*8)
            capacity=60*Modulation(p.modulation).bits_per_symbol
            blocks=2+(HEADER_SIZE*24+59)//60+(count+capacity-1)//capacity
            goodput=payload_bytes*8*self.sample_rate/(80*blocks)*prob
            decisions.append(LinkDecision(p,prob,goodput))
        return max(decisions,key=lambda d:(d.expected_goodput,d.probability)) if decisions else None

    def encode(self,payload,snr_db,sequence=0,backend="cpu"):
        if not isinstance(payload,bytes):
            raise ValueError("payload must be bytes")
        d=self.select(snr_db,len(payload))
        if d is None:
            return None,None
        p=d.profile
        return d,BackendTransmitter(backend=backend).encode(payload,p.modulation,p.coding,p.target_rate,sequence)

def calibrate(profiles,snr_values,packets=10,payload_bytes=32,seed=42):
    table={}
    for p in profiles:
        table[p]=[]
        for snr in sorted(set(snr_values)):
            r=benchmark_link(p.modulation,p.coding,WirelessChannel(snr_db=snr,seed=seed),packets,payload_bytes,target_rate=p.target_rate)
            table[p].append((snr,r.successful/r.packets))
    return table
