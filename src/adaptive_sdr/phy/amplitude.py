"""Coherent M-ASK and envelope-detected OOK reference modems."""
import numpy as np
from .constellation import Constellation


def ask(order=2):
    if not isinstance(order,int) or order < 2 or order > 4096 or order & (order-1):
        raise ValueError("ASK order must be a power of two from 2 to 4096")
    i = np.arange(order)
    points = np.empty(order,dtype=np.complex128)
    points[i ^ (i >> 1)] = 2*i-order+1
    return Constellation(points)


def ook_modulate(bits):
    return Constellation(np.array([0,1])).modulate(bits)


def ook_demodulate(samples, amplitude=np.sqrt(2)):
    x = np.asarray(samples)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("finite sample vector required")
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("positive finite on-state amplitude required")
    return (np.abs(x) >= amplitude/2).astype(np.uint8)
