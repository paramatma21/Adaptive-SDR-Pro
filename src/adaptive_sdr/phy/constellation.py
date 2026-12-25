"""Reference complex-baseband constellation mapper and hard demapper."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Constellation:
    points: np.ndarray

    def __post_init__(self):
        p = np.array(self.points, dtype=np.complex128, copy=True)
        if p.ndim != 1 or len(p) < 2 or len(p) & (len(p)-1) or not np.isfinite(p).all() or len(np.unique(p)) != len(p):
            raise ValueError("distinct finite power-of-two constellation required")
        p /= np.sqrt(np.mean(np.abs(p)**2))
        p.setflags(write=False)
        object.__setattr__(self, "points", p)

    @property
    def bits_per_symbol(self):
        return len(self.points).bit_length()-1

    def modulate(self, bits):
        b = np.asarray(bits)
        k = self.bits_per_symbol
        if b.ndim != 1 or len(b)%k or not np.isin(b,[0,1]).all():
            raise ValueError("binary vector aligned to symbol width required")
        indices = b.astype(np.int64).reshape(-1,k) @ (1 << np.arange(k-1,-1,-1))
        return self.points[indices]

    def demodulate(self, samples):
        x = np.asarray(samples, dtype=np.complex128)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("finite sample vector required")
        k = self.bits_per_symbol
        out = np.empty(len(x), dtype=np.int64)
        block = max(1, 262144//len(self.points))
        for i in range(0,len(x),block):
            out[i:i+block] = np.argmin(np.abs(x[i:i+block,None]-self.points[None,:])**2, axis=1)
        return ((out[:,None] >> np.arange(k-1,-1,-1)) & 1).astype(np.uint8).ravel()


def psk(order):
    if not isinstance(order,int) or order < 2 or order > 4096 or order & (order-1):
        raise ValueError("PSK order must be a power of two from 2 to 4096")
    i = np.arange(order)
    points = np.empty(order, dtype=np.complex128)
    points[i ^ (i >> 1)] = np.exp(2j*np.pi*i/order)
    return Constellation(points)


def qam(order):
    """Rectangular Gray-labelled QAM; square when log2(order) is even."""
    if not isinstance(order,int) or order < 4 or order > 4096 or order & (order-1):
        raise ValueError("QAM order must be a power of two from 4 to 4096")
    k = order.bit_length()-1
    nx, ny = 1 << ((k+1)//2), 1 << (k//2)
    i,j = np.meshgrid(np.arange(nx),np.arange(ny),indexing="ij")
    labels = ((i ^ (i>>1)) * ny + (j ^ (j>>1))).ravel()
    points = np.empty(order,dtype=np.complex128)
    points[labels] = ((2*i-nx+1)+1j*(2*j-ny+1)).ravel()
    return Constellation(points)
