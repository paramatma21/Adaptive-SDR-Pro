"""Ideal complex-baseband analog modulation reference algorithms."""
import numpy as np
from scipy.signal import hilbert


def _vector(x, real=False):
    a = np.asarray(x)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (real and np.iscomplexobj(a)):
        raise ValueError("nonempty finite vector required")
    return a


def _positive(x):
    if not np.isfinite(x) or x <= 0:
        raise ValueError("positive finite parameter required")
    return x


def am_modulate(message, depth=0.8):
    m = _vector(message, True)
    _positive(depth)
    if np.any(1+depth*m < 0):
        raise ValueError("AM overmodulation")
    return (1+depth*m).astype(np.complex128)


def am_demodulate(iq, depth=0.8):
    return (np.abs(_vector(iq))-1)/_positive(depth)


def fm_modulate(message, sample_rate, deviation):
    m = _vector(message, True)
    scale = 2*np.pi*_positive(deviation)/_positive(sample_rate)
    if np.any(np.abs(scale*m) >= np.pi):
        raise ValueError("instantaneous frequency exceeds Nyquist")
    return np.exp(1j*np.cumsum(scale*m))


def fm_demodulate(iq, sample_rate, deviation):
    x = _vector(iq)
    scale = 2*np.pi*_positive(deviation)/_positive(sample_rate)
    return np.angle(x[1:]*np.conj(x[:-1]))/scale


def pm_modulate(message, sensitivity=1.0):
    m = _vector(message, True)
    k = _positive(sensitivity)
    if np.any(np.abs(k*m) >= np.pi):
        raise ValueError("phase outside principal interval")
    return np.exp(1j*k*m)


def pm_demodulate(iq, sensitivity=1.0):
    return np.angle(_vector(iq))/_positive(sensitivity)


def ssb_modulate(message, sideband="usb"):
    m = _vector(message, True)
    if sideband not in ("usb","lsb"):
        raise ValueError("sideband must be usb or lsb")
    x = hilbert(m)
    return x if sideband == "usb" else np.conj(x)


def ssb_demodulate(iq):
    return np.real(_vector(iq))
