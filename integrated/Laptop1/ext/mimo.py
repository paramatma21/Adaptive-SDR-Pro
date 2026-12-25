"""Baseband diversity and 2x2 processing. h[r, t] is the flat channel from TX antenna t to RX antenna r.
Total transmit power is normalised to 1 in every mode. No UHD two-channel streaming is implemented."""
import numpy as np


def estimate(rx, pilots):
    """rx (nr, n), pilots (nt, n) orthogonal or full rank -> h (nr, nt)."""
    return rx @ pilots.conj().T @ np.linalg.inv(pilots @ pilots.conj().T)


def mrc(rx, h):
    """SIMO maximal-ratio combining; h (nr,)."""
    return (h.conj() @ rx) / np.sum(np.abs(h) ** 2)


def alamouti_encode(s):
    s = np.asarray(s)
    s = np.concatenate([s, np.ones(len(s) % 2)])
    a, b = s[0::2], s[1::2]
    x = np.empty((2, len(s)), complex)
    x[0, 0::2], x[0, 1::2] = a, -b.conj()
    x[1, 0::2], x[1, 1::2] = b, a.conj()
    return x / np.sqrt(2)


def alamouti_decode(rx, h):
    """MISO (nr=1) or 2x2 diversity; rx (nr, n), h (nr, 2)."""
    r1, r2 = rx[:, 0::2], rx[:, 1::2]
    g1, g2 = h[:, :1], h[:, 1:]
    den = np.sum(np.abs(h) ** 2) / np.sqrt(2)
    out = np.empty(rx.shape[1], complex)
    out[0::2] = np.sum(g1.conj() * r1 + g2 * r2.conj(), 0) / den
    out[1::2] = np.sum(g2.conj() * r1 - g1 * r2.conj(), 0) / den
    return out


def sm_encode(s):
    s = np.asarray(s)
    s = np.concatenate([s, np.ones(len(s) % 2)])
    return np.stack([s[0::2], s[1::2]]) / np.sqrt(2)


def sm_detect(rx, h, noise_var):
    """2x2 spatial multiplexing, linear MMSE."""
    a = h / np.sqrt(2)
    w = np.linalg.solve(a.conj().T @ a + noise_var * np.eye(2), a.conj().T)
    z = w @ rx
    z /= np.real(np.diag(w @ a))[:, None]
    return z.T.ravel()
