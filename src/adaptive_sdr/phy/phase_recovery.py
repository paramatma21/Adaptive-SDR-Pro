"""Pilot phase estimation and stateful PSK carrier tracking."""
import numpy as np
from .synchronization import _vector


def estimate_phase(received,reference):
    y,p = _vector(received),_vector(reference)
    if y.shape!=p.shape:
        raise ValueError("pilot shapes differ")
    z = np.vdot(p,y)
    if abs(z)==0:
        raise ValueError("no usable pilot correlation")
    return float(np.angle(z))


class CarrierLoop:
    """Second-order decision-directed PSK loop, with persistent state."""
    def __init__(self,order=2,alpha=0.08,beta=0.002,phase=0.0):
        if order not in (2,4,8,16) or not np.isfinite([alpha,beta,phase]).all() or not 0<alpha<1 or not 0<=beta<alpha:
            raise ValueError("invalid loop parameters")
        self.order,self.alpha,self.beta = order,alpha,beta
        self.phase,self.frequency = float(phase),0.0

    def process(self,iq):
        x = _vector(iq)
        y = np.empty_like(x)
        for i,s in enumerate(x):
            z = s*np.exp(-1j*self.phase)
            y[i] = z
            error = np.angle(z**self.order)/self.order
            self.frequency += self.beta*error
            self.phase = (self.phase+self.frequency+self.alpha*error+np.pi)%(2*np.pi)-np.pi
        return y


class CostasLoop(CarrierLoop):
    """BPSK/QPSK Costas-type phase detector for axis-aligned PSK."""
    def __init__(self,order=2,**kwargs):
        if order not in (2,4):
            raise ValueError("Costas loop supports BPSK and QPSK")
        super().__init__(order,**kwargs)
