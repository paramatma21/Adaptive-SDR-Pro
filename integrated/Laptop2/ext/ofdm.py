"""OFDM, 64-point FFT, CP 16: 48 data + 4 pilot subcarriers. Schmidl-Cox style timing/CFO preamble,
long training symbol for channel estimation, one-tap equaliser, pilot phase tracking."""
import numpy as np

N, CP = 64, 16
USED = np.array([k for k in range(-26, 27) if k])
PILOT = np.array([-21, -7, 7, 21])
DATA = np.array([k for k in USED if k not in PILOT])
_rng = np.random.default_rng(2026)
_TRAIN = _rng.choice([-1.0, 1.0], len(USED))
_SYNC = np.where(USED % 2 == 0, _rng.choice([-1.0, 1.0], len(USED)) * np.sqrt(2), 0)


def _symbol(carriers, values, cp=CP):
    grid = np.zeros(N, complex)
    grid[carriers % N] = values
    t = np.fft.ifft(grid) * N / np.sqrt(len(USED))
    return np.concatenate([t[-cp:], t])


def modulate(symbols):
    symbols = np.asarray(symbols)
    pad = -len(symbols) % len(DATA)
    blocks = np.concatenate([symbols, np.ones(pad)]).reshape(-1, len(DATA))   # serial to parallel
    body = []
    for b in blocks:
        grid = np.zeros(N, complex)
        grid[DATA % N], grid[PILOT % N] = b, 1
        body.append(_symbol(np.arange(N), grid))
    return np.concatenate([_symbol(USED, _SYNC), _symbol(USED, _TRAIN)] + body).astype(np.complex64)


def demodulate(rx, nsym, expected=None):
    """Return (equalised data symbols, per-symbol noise variance, CFO in cycles/sample) or None."""
    rx = np.asarray(rx, complex)
    half, L = N // 2, N + CP
    ref = _symbol(USED, _TRAIN)[CP:]                    # training symbol without its prefix
    if expected is None:                                # blind search (standalone use)
        prod = np.conj(rx[:-half]) * rx[half:]
        corr = np.convolve(prod, np.ones(half), "valid")
        energy = np.convolve(np.abs(rx[half:]) ** 2, np.ones(half), "valid")
        metric = np.abs(corr) ** 2 / np.maximum(energy, 1e-12) ** 2
        metric[energy < 0.2 * energy.max()] = 0
        hits = np.flatnonzero(metric > 0.5)
        if not len(hits):
            return None
        win = slice(hits[0], hits[0] + 2 * L)
        coarse = np.angle(corr[win][np.argmax(metric[win])]) / (2 * np.pi * half)
        y = rx * np.exp(-2j * np.pi * coarse * np.arange(len(rx)))
        lo = max(0, hits[0])
        xc = np.abs(np.correlate(y[lo:lo + 4 * L], ref, "valid"))
        if not len(xc):
            return None
        first = np.flatnonzero(xc > 0.6 * xc.max())[0]
        train = lo + first + int(np.argmax(xc[first:first + CP]))
    else:                                               # burst position known from the frame preamble
        a = expected + CP
        if a < 0 or expected + 2 * L + N + 48 > len(rx):
            return None
        coarse = np.angle(np.vdot(rx[a:a + half], rx[a + half:a + N])) / (2 * np.pi * half)
        y = rx * np.exp(-2j * np.pi * coarse * np.arange(len(rx)))
        lo = max(0, expected + L + CP - 48)
        xc = np.abs(np.correlate(y[lo:lo + N + 96], ref, "valid"))
        first = np.flatnonzero(xc > 0.6 * xc.max())[0]
        train = lo + first + int(np.argmax(xc[first:first + CP]))
    start = train - 4                                   # back off into the cyclic prefix
    blocks = -(-nsym // len(DATA))
    if start < 0 or start + N + L * blocks > len(y):
        return None
    # Fine CFO from the cyclic prefixes of every symbol (skip samples hit by the previous symbol).
    acc = 0j
    for i in range(1, blocks + 1):
        a = start + L * i - CP
        acc += np.vdot(y[a + 6:a + CP - 4], y[a + 6 + N:a + CP - 4 + N])
    fine = np.angle(acc) / (2 * np.pi * N)
    y = y * np.exp(-2j * np.pi * fine * np.arange(len(y)))
    ls = np.fft.fft(y[start:start + N])[USED % N] / _TRAIN
    taps = np.arange(-2, CP + 1)                        # delay-limited least-squares channel fit
    F = np.exp(-2j * np.pi * np.outer(np.arange(N), taps) / N)
    H = F @ np.linalg.lstsq(F[USED % N], ls, rcond=1e-3)[0]
    out, nv = [], []
    for i in range(blocks):
        a = start + L * (i + 1)
        Y = np.fft.fft(y[a:a + N])
        cpe = np.angle(np.sum(Y[PILOT % N] * np.conj(H[PILOT % N])))
        Y = Y * np.exp(-1j * cpe)
        g = H[DATA % N]
        out.append(Y[DATA % N] / g)
        err = np.mean(np.abs(Y[PILOT % N] - H[PILOT % N]) ** 2)
        nv.append(np.maximum(err, 1e-4) / np.maximum(np.abs(g) ** 2, 1e-9))
    return np.concatenate(out)[:nsym], np.concatenate(nv)[:nsym], coarse + fine, start
