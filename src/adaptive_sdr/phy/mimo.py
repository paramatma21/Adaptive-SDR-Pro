"""Deterministic 2x2 MIMO PHY primitives for software validation.

Arrays use channel-major layout: (2, samples/symbols). These routines are
baseband algorithms and do not claim RF synchronization or calibration.
"""
import numpy as np


def _matrix(value, name):
    x = np.asarray(value, dtype=np.complex128)
    if x.shape != (2, 2) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite 2x2 complex matrix")
    return x


def _streams(value, name):
    x = np.asarray(value, dtype=np.complex128)
    if x.ndim != 2 or x.shape[0] != 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite channel-major 2xN array")
    return x


def estimate_channel_ls(transmitted, received):
    """Estimate H in Y=H@X using two or more independent pilot streams."""
    x, y = _streams(transmitted, "transmitted pilots"), _streams(received, "received pilots")
    if x.shape[1] != y.shape[1]:
        raise ValueError("pilot lengths must match")
    gram = x @ x.conj().T
    if np.linalg.matrix_rank(gram) != 2:
        raise ValueError("pilot matrix must excite both transmit channels")
    return (y @ x.conj().T) @ np.linalg.inv(gram)


def spatial_multiplex(transmitted, channel):
    """Apply a flat 2x2 channel to two simultaneous spatial streams."""
    x, h = _streams(transmitted, "transmitted streams"), _matrix(channel, "channel")
    return h @ x


def equalize_zf(received, channel, *, max_condition=1e10):
    """Zero-forcing 2x2 detector; rejects singular/ill-conditioned channels."""
    y, h = _streams(received, "received streams"), _matrix(channel, "channel")
    condition = np.linalg.cond(h)
    if not np.isfinite(condition) or condition > max_condition:
        raise ValueError("MIMO channel is singular or ill-conditioned")
    return np.linalg.solve(h, y)


def equalize_mmse(received, channel, noise_variance, symbol_variance=1.0):
    """Linear MMSE 2x2 detector for spatially multiplexed streams."""
    y, h = _streams(received, "received streams"), _matrix(channel, "channel")
    if (not np.isfinite([noise_variance, symbol_variance]).all()
            or noise_variance < 0 or symbol_variance <= 0):
        raise ValueError("invalid noise or symbol variance")
    regularizer = noise_variance / symbol_variance
    return np.linalg.solve(h.conj().T @ h + regularizer * np.eye(2), h.conj().T @ y)


def alamouti_encode(symbols):
    """Encode symbols as a 2-TX Alamouti block (TX channels x time slots)."""
    s = np.asarray(symbols, dtype=np.complex128)
    if s.ndim != 1 or len(s) == 0 or len(s) % 2 or not np.isfinite(s).all():
        raise ValueError("symbols must be a non-empty finite even-length vector")
    out = np.empty((2, len(s)), dtype=np.complex128)
    out[0, 0::2], out[1, 0::2] = s[0::2], s[1::2]
    out[0, 1::2], out[1, 1::2] = -np.conj(s[1::2]), np.conj(s[0::2])
    return out


def alamouti_decode(received, channel):
    """Decode one or more Alamouti blocks; H has 2 RX x 2 TX coefficients."""
    y, h = _streams(received, "received Alamouti blocks"), _matrix(channel, "channel")
    if y.shape[1] % 2:
        raise ValueError("received sample count must contain complete two-slot blocks")
    gain = float(np.sum(np.abs(h) ** 2))
    if gain <= np.finfo(float).tiny:
        raise ValueError("zero MIMO channel gain")
    out = np.empty(y.shape[1], dtype=np.complex128)
    for k in range(0, y.shape[1], 2):
        y0, y1 = y[:, k], y[:, k + 1]
        out[k] = np.sum(np.conj(h[:, 0]) * y0 + h[:, 1] * np.conj(y1)) / gain
        out[k + 1] = np.sum(np.conj(h[:, 1]) * y0 - h[:, 0] * np.conj(y1)) / gain
    return out


def align_channels(samples, offsets):
    """Align two captures by measured integer sample offsets.

    offsets[i] is channel i's sample index for a shared time origin. The
    output covers only the common interval. Fractional timing and CFO are
    intentionally outside this routine.
    """
    x = _streams(samples, "captured channels")
    o = np.asarray(offsets)
    if o.shape != (2,) or not np.issubdtype(o.dtype, np.integer):
        raise ValueError("offsets must contain two integer sample offsets")
    start, end = int(np.max(o)), int(np.min(o + x.shape[1]))
    if end <= start:
        raise ValueError("channels have no overlapping sample interval")
    return np.stack([x[i, start - int(o[i]):end - int(o[i])] for i in range(2)])


def calibrate_channels(samples, reference):
    """Correct per-RX complex gain/phase using known non-zero references."""
    x = _streams(samples, "captured channels")
    r = np.asarray(reference, dtype=np.complex128)
    if r.shape != (2,) or not np.isfinite(r).all() or np.any(np.abs(r) <= 1e-12):
        raise ValueError("reference must contain two finite non-zero values")
    measured = np.mean(x, axis=1)
    if np.any(np.abs(measured) <= 1e-12):
        raise ValueError("cannot calibrate a zero channel")
    return x * (r / measured)[:, None]


def throughput_bps(delivered_bits, elapsed_seconds):
    if (not isinstance(delivered_bits, (int, np.integer)) or delivered_bits < 0
            or not np.isfinite(elapsed_seconds) or elapsed_seconds <= 0):
        raise ValueError("invalid throughput measurement")
    return int(delivered_bits) / float(elapsed_seconds)


def bit_error_rate(transmitted_bits, received_bits):
    a, b = np.asarray(transmitted_bits), np.asarray(received_bits)
    if a.ndim != 1 or b.shape != a.shape or len(a) == 0:
        raise ValueError("bit arrays must be non-empty and have equal shape")
    if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("bit arrays must contain only 0 and 1")
    return float(np.count_nonzero(a != b) / len(a))


def packet_error_rate(transmitted_packets, lost_packets):
    if (not isinstance(transmitted_packets, (int, np.integer)) or transmitted_packets <= 0
            or not isinstance(lost_packets, (int, np.integer))
            or not 0 <= lost_packets <= transmitted_packets):
        raise ValueError("invalid packet counts")
    return float(lost_packets / transmitted_packets)
