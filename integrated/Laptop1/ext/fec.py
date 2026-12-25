"""K=7 rate-1/2 convolutional code (171,133 octal), block interleaver, soft-decision Viterbi, CRC32.
LLR convention: positive means bit 0."""
import zlib
import numpy as np
from . import __name__ as _  # noqa: F401  (adds the project folder to sys.path)
import asdr_mm_protocol as P

K, POLY, NS = 7, (0o171, 0o133), 64
_REG = np.array([[(b << 6) | s for b in (0, 1)] for s in range(NS)])
_OUT = np.array([[[bin(r & g).count("1") & 1 for g in POLY] for r in row] for row in _REG])
# predecessor table: next state n = reg >> 1, input bit = n >> 5
_PREV = np.array([[((n << 1) & 63) | j for j in (0, 1)] for n in range(NS)])
_BIT = np.arange(NS) >> 5
_SIGN = 1.0 - 2.0 * _OUT[_PREV, _BIT[:, None]]          # (state, predecessor, output)


def encode(bits):
    bits = np.concatenate([np.asarray(bits, np.uint8), np.zeros(K - 1, np.uint8)])
    out = np.zeros((len(bits), 2), np.uint8)
    for i, g in enumerate(POLY):
        taps = np.array([(g >> (6 - k)) & 1 for k in range(K)])
        out[:, i] = np.convolve(bits, taps)[:len(bits)] & 1
    return out.ravel()


def viterbi(llr):
    llr = np.asarray(llr, np.float64).reshape(-1, 2)
    metric = np.full(NS, -1e18)
    metric[0] = 0.0
    back = np.zeros((len(llr), NS), np.uint8)
    rows = np.arange(NS)
    for t, pair in enumerate(llr):
        cand = metric[_PREV] + _SIGN @ pair
        back[t] = cand[:, 1] > cand[:, 0]
        metric = cand[rows, back[t]]
    state, bits = 0, np.zeros(len(llr), np.uint8)
    for t in range(len(llr) - 1, -1, -1):
        bits[t] = state >> 5
        state = _PREV[state, back[t, state]]
    return bits[:-(K - 1)]


def viterbi_batch(llr):
    """Decode many equal-length blocks at once; llr shape (blocks, 2*steps)."""
    llr = np.asarray(llr, np.float32)
    llr = llr.reshape(len(llr), -1, 2)
    blocks, steps = llr.shape[:2]
    sign = _SIGN.astype(np.float32)
    s0, s1, p0, p1 = sign[:, 0, :], sign[:, 1, :], _PREV[:, 0], _PREV[:, 1]
    metric = np.full((blocks, NS), -1e9, np.float32)
    metric[:, 0] = 0
    back = np.zeros((steps, blocks, NS), bool)
    for t in range(steps):
        a, b = llr[:, t, :1], llr[:, t, 1:]
        c0 = metric[:, p0] + a * s0[:, 0] + b * s0[:, 1]
        c1 = metric[:, p1] + a * s1[:, 0] + b * s1[:, 1]
        back[t] = c1 > c0
        metric = np.where(back[t], c1, c0)
    state, rows = np.zeros(blocks, int), np.arange(blocks)
    bits = np.zeros((blocks, steps), np.uint8)
    for t in range(steps - 1, -1, -1):
        bits[:, t] = state >> 5
        state = _PREV[state, back[t, rows, state].astype(int)]
    return bits[:, :-(K - 1)]


def permutation(n, depth=32):
    idx = np.arange(int(np.ceil(n / depth)) * depth).reshape(-1, depth).T.ravel()
    return idx[idx < n]


def llr(symbols, mod, noise_var=0.1):
    """Max-log soft demapping against the project's own constellation."""
    b = {"BPSK": 1, "QPSK": 2, "16QAM": 4}[mod]
    labels = ((np.arange(2 ** b)[:, None] >> np.arange(b - 1, -1, -1)) & 1).astype(np.uint8)
    pts = P.map_bits(labels.ravel(), mod)
    d = np.abs(np.asarray(symbols)[:, None] - pts[None, :]) ** 2
    nv = np.maximum(np.broadcast_to(noise_var, len(symbols)), 1e-6)[:, None]
    out = [d[:, labels[:, k] == 1].min(1) - d[:, labels[:, k] == 0].min(1) for k in range(b)]
    return (np.stack(out, 1) / nv).ravel()


def protect(payload: bytes, mod: str):
    """payload + CRC32 -> coded, interleaved, mapped symbols."""
    raw = payload + zlib.crc32(payload).to_bytes(4, "big")
    coded = encode(np.unpackbits(np.frombuffer(raw, np.uint8)))
    n_bps = {"BPSK": 1, "QPSK": 2, "16QAM": 4}[mod]
    coded = np.concatenate([coded, np.zeros(-len(coded) % n_bps, np.uint8)])
    return P.map_bits(coded[permutation(len(coded))], mod)


def recover(symbols, nbytes: int, mod: str, noise_var=0.1):
    """Return the payload, or None when the CRC fails."""
    soft = llr(symbols, mod, noise_var)
    deint = np.zeros_like(soft)
    deint[permutation(len(soft))] = soft
    raw = np.packbits(viterbi(deint[:2 * ((nbytes + 4) * 8 + K - 1)])).tobytes()
    body, crc = raw[:nbytes], raw[nbytes:nbytes + 4]
    return body if zlib.crc32(body).to_bytes(4, "big") == crc else None
