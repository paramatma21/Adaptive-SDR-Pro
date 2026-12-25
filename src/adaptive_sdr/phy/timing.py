"""Reference interpolating symbol timing loops for matched-filtered IQ."""
import numpy as np
from .synchronization import _vector


class TimingRecovery:
    def __init__(self,sps=4,method="gardner",gain=0.03,rate_gain=0.0001,initial=0.0):
        if method not in ("gardner","mm") or not np.isfinite([sps,gain,rate_gain,initial]).all() or sps<2 or not 0<gain<1 or not 0<=rate_gain<gain or initial<0:
            raise ValueError("invalid timing parameters")
        self.sps=float(sps)
        self.method=method
        self.gain=gain
        self.rate_gain=rate_gain
        self.position=float(initial)
        self.omega=float(sps)
        self.buffer=np.empty(0,dtype=complex)
        self.previous=None
        self.previous_position=None

    def process(self,iq):
        self.buffer=np.concatenate((self.buffer,_vector(iq)))
        out=[]
        def interp(t):
            i=int(t)
            f=t-i
            return self.buffer[i]*(1-f)+self.buffer[i+1]*f
        while self.position+1<len(self.buffer):
            z=interp(self.position)
            error=0.0
            if self.previous is not None:
                if self.method=="gardner":
                    mid=interp((self.previous_position+self.position)/2)
                    error=float(np.real(np.conj(mid)*(self.previous-z)))
                else:
                    # Axis-aligned BPSK hard decisions.
                    a=1 if self.previous.real>=0 else -1
                    b=1 if z.real>=0 else -1
                    error=float(np.real(a*z-b*self.previous))
                error=float(np.clip(error,-1,1))
            out.append(z)
            self.previous=z
            self.previous_position=self.position
            self.omega=float(np.clip(self.omega+self.rate_gain*error,0.9*self.sps,1.1*self.sps))
            self.position+=self.omega+self.gain*error
        if self.previous_position is not None:
            drop=int(self.previous_position)
            self.buffer=self.buffer[drop:]
            self.position-=drop
            self.previous_position-=drop
        return np.asarray(out,dtype=complex)
