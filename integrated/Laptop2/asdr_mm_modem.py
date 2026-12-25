#!/usr/bin/env python3
"""BPSK/QPSK/16-QAM modem for the ASDR project (hardware independent, NumPy/SciPy only).

TX : symbols -> 4x zero-stuff -> unit-energy RRC (same taps as the working BPSK receiver) -> periodic stream.
RX : pilot search + CFO estimate reuse asdr_bpsk_decoder_core (unchanged, proven on air).
     Per packet: header correlation (known guard+preamble in the packet's own constellation)
     gives integer + fractional timing; the known header and the known trailing guard give a
     complex channel gain at both ends of the packet (two-point gain/phase interpolation);
     hard decisions -> Format-A CRC32.  Fallback variants: header-only gain and decision-directed
     phase smoothing.  Timing is tracked packet to packet, and the pilot is re-located in every
     repetition so TX/RX clock drift cannot accumulate.

PART 8 (merge): the 16-QAM repetition-combining recovery from the separate 16-QAM fix is merged INTO this Part 5/7
modem.  Nothing above was removed: demod_packet() keeps known_raw and gains collect_16qam; decode_cycle() collects the
equalised symbols of 16-QAM data packets whose CRC failed; decode_capture() runs _combine_16qam() once all repetitions
of a capture are decoded.  A combined packet is accepted ONLY if its own Format-A CRC32 passes (SHA-256 of the whole
file is still checked by RxSession).  The per-repetition counters data_ok / data_slots are NOT changed by combining
(they stay the single-copy CRC statistics the AI model was trained to predict).

PART 5 additions (additive; every pre-existing function, key and signature keeps its behaviour):
  * pilot_stats(): adds "esn0_db" (same number as "snr_db"; it IS Es/N0, not SNR in 1 MHz) and "valid".
  * demod_packet(..., known_raw=None): adds "evm_known2" = EVM^2 against the KNOWN transmitted symbols.
  * frame_level(): RMS / peak / clipped-sample fraction measured on the real I/Q of a frame window.
  * decode_cycle(): records per-modulation detection count, known-symbol EVM and the frame level.
  * decode_feedback_ex(): like decode_feedback() but also returns reverse-link quality (pilot Es/N0,
    CFO, how many of the 3 report copies passed CRC).  decode_feedback() is unchanged.
FEEDBACK REPETITION-COMBINING FIX (reverse link):  on a real 2.4 GHz channel the 35 ms feedback packets are hit by
bursts of in-band interference (about 3 ms long, spaced about 102.4 ms apart in the supplied capture), so no single
copy of the report passed CRC although every pilot and header was detected.  The same report is on the air hundreds of
times per capture (3 copies per frame, a frame every 147,200 samples).  decode_feedback() / decode_feedback_ex() keep
their original per-copy path FIRST; only when it finds nothing do they combine the equalised copies of ALL repeated
frames in the capture (bit-wise majority, impulse-erased soft sum, clipped soft sum).  A combined result is accepted
ONLY if the original Format-A guards + preamble + length + CRC32, packet id FB_ID and P.validate_report() all pass; the
TX session id / sequence-number checks in asdr_mm_link.TxSession.on_report() are unchanged.  Public signatures and the
existing result keys are unchanged; decode_feedback_ex() adds "combined" and "combined_copies".
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import fft as sfft
from scipy import ndimage, optimize, signal

import asdr_bpsk_decoder_core as core
import asdr_mm_protocol as P
import pilot_spec as spec

SPS = P.SPS
RATE = P.RATE
DELAY = 44                      # 22 TX + 22 RX filter group delay in samples
MIN_HDR_SCORE = 0.45
TRACK_SCORE = 0.6
PILOT_MIN_SCORE = 0.30          # below this the pilot Es/N0 figure is reported as invalid
CLIP_LEVEL = 0.95               # |I| or |Q| above this counts as a clipped sample (full scale = 1.0)
SOFT16_BUDGET_BYTES = 300_000_000   # max memory for equalised 16-QAM copies kept for combining (per capture)
GAIN_RATIO_MIN = 0.35           # |trailer gain| / |header gain| outside [0.35, 1/0.35] => signal ended inside the packet

_HDR_BYTES = P.GUARD + P.PREAMBLE
_TRL_BYTES = P.GUARD            # 32 x A5; 64-QAM uses the last 30 bytes (a whole number of symbols)
_ref_cache: dict = {}
_pw_cache: dict = {}


def refs(mod: str):
    if mod not in _ref_cache:
        trl = _TRL_BYTES[:30] if mod == "64QAM" else _TRL_BYTES
        _ref_cache[mod] = (P.bytes_to_symbols(_HDR_BYTES, mod), P.bytes_to_symbols(trl, mod))
    return _ref_cache[mod]


# ---------------------------------------------------------------- transmit side
def rrc():
    return core.rrc_taps()


def tx_shape(symbols, periodic: bool = True) -> np.ndarray:
    """Unit-energy RRC pulse shaping.  periodic=True wraps the filter tail onto the head so a
    repeated frame is exactly the steady-state continuous waveform."""
    h = rrc().astype(np.float32)
    up = np.zeros(len(symbols) * SPS, np.complex64)
    up[::SPS] = symbols
    full = np.convolve(up, h).astype(np.complex64)
    y = full[:len(up)].copy()
    if periodic:
        tail = full[len(up):]
        y[:len(tail)] += tail
    return y


def original_bpsk_level_scale() -> float:
    """GNU Radio firdes taps sum to 1; ours have unit energy.  This factor gives the same
    output level as the original working BPSK transmitter chain at --scale 1.0."""
    return float(1.0 / np.sum(rrc().astype(np.float64)))


def pilot_wave() -> np.ndarray:
    if "pw" not in _pw_cache:
        up = np.zeros(spec.PILOT_SYMBOLS * SPS, np.complex64)
        up[::SPS] = spec.pilot_symbols()
        _pw_cache["pw"] = np.convolve(up, rrc())[:len(up)].astype(np.complex64)
    return _pw_cache["pw"]


# ---------------------------------------------------------------- matched filter view
class Matched:
    """Lazy chunked RRC matched filter over a (possibly huge) capture; result equals lfilter."""
    CH = 1 << 21

    def __init__(self, rx):
        self.rx = rx
        self.n = len(rx)
        self.h = rrc().astype(np.float32)
        self.cache: dict = {}
        # Receiver DC offset (B210 LO leakage / ADC offset).  A few percent of DC already costs 64-QAM several dB.
        # It is estimated from the zero-mean PRBS pilot only (estimate_dc); NOT from the whole capture, because the
        # frame contains long runs of identical symbols (zero-padded metadata) that would bias the mean.
        self.dc = np.complex64(0)
        self.cfo_correction = 0.0

    def set_cfo(self, cfo: float):
        """Derotate before RRC filtering for high CFO; keep original low-CFO chain."""
        correction = float(cfo) if abs(cfo) >= 10000 else 0.0
        if abs(correction - self.cfo_correction) > 0.5:
            self.cache.clear()
            self.cfo_correction = correction

    def estimate_dc(self, anchor: int):
        """Set the DC estimate from the pilot window starting at rx sample `anchor`; drops cached filter output."""
        lo, hi = anchor + 2000, anchor + 4 * spec.PILOT_SYMBOLS - 2000
        if lo >= 0 and hi <= self.n and hi > lo:
            self.dc = np.complex64(np.mean(np.asarray(self.rx[lo:hi], np.complex64)))
            self.cache = {}

    def _chunk(self, c):
        if c in self.cache:
            return self.cache[c]
        lo = c * self.CH
        hi = min(self.n, lo + self.CH)
        pre = max(0, lo - (len(self.h) - 1))
        seg = np.asarray(self.rx[pre:hi], np.complex64) - self.dc
        if self.cfo_correction:
            t = (np.arange(len(seg), dtype=np.float64) + pre) / RATE
            seg = seg * np.exp(-2j * np.pi * self.cfo_correction * t).astype(np.complex64)
        y = signal.lfilter(self.h, [1.0], seg)[lo - pre:].astype(np.complex64)
        if len(self.cache) >= 4:
            self.cache.pop(next(iter(self.cache)))
        self.cache[c] = y
        return y

    def get(self, lo, hi):
        if lo < 0 or hi > self.n or hi <= lo:
            return None
        out = []
        for c in range(lo // self.CH, (hi - 1) // self.CH + 1):
            y = self._chunk(c)
            a = max(lo, c * self.CH) - c * self.CH
            b = min(hi, (c + 1) * self.CH) - c * self.CH
            out.append(y[a:b])
        return out[0].copy() if len(out) == 1 else np.concatenate(out)


def interp_taps(mu: float) -> np.ndarray:
    j = np.arange(-3, 5, dtype=np.float64)
    x = j - mu
    h = np.sinc(x) * 0.5 * (1 + np.cos(np.pi * x / 4.6))
    return (h / h.sum()).astype(np.float32)


def sample_at(M: Matched, pos: int, mu: float, nsym: int):
    a = M.get(pos - 3, pos + SPS * (nsym - 1) + 5)
    if a is None:
        return None
    t = interp_taps(mu)
    idx = SPS * np.arange(nsym)
    y = np.zeros(nsym, np.complex64)
    for jj in range(8):
        y += t[jj] * a[jj + idx]
    return y


def locate(M: Matched, pred: int, ref: np.ndarray, cfo: float, radius: int):
    """Header correlation: returns (position, fractional mu, score, offset_from_pred) or None."""
    nh = len(ref)
    first = pred - radius
    lo = first - 4
    hi = pred + radius + SPS * (nh - 1) + 5
    a = M.get(lo, hi)
    if a is None:
        return None
    residual_cfo = cfo - M.cfo_correction
    a = a * np.exp(-2j * np.pi * residual_cfo * np.arange(len(a)) / RATE).astype(np.complex64)
    d = np.arange(2 * radius + 1)
    Z = a[4 + d[:, None] + SPS * np.arange(nh)[None, :]]
    num = np.abs(Z @ np.conj(ref))
    den = np.linalg.norm(ref) * np.maximum(np.linalg.norm(Z, axis=1), 1e-12)
    s = num / den
    b = int(np.argmax(s))
    mu = 0.0
    if 0 < b < 2 * radius:
        den2 = s[b - 1] - 2 * s[b] + s[b + 1]
        if den2 < 0:
            mu = float(np.clip(0.5 * (s[b - 1] - s[b + 1]) / den2, -0.5, 0.5))
    return first + b, mu, float(s[b]), b - radius


# ---------------------------------------------------------------- packet demodulation
def _equalise(z, mod, variant, g0, g1, nh, nt):
    n = len(z)
    if variant == "header":
        return z / g0
    c0 = (nh - 1) / 2.0
    c1 = n - nt + (nt - 1) / 2.0
    t = np.arange(n)
    frac = (t - c0) / (c1 - c0)
    phase = np.angle(g0) + np.angle(g1 * np.conj(g0)) * frac
    amp = np.abs(g0) + (np.abs(g1) - np.abs(g0)) * frac
    zeq = z / np.maximum(amp, 1e-9) * np.exp(-1j * phase)
    if variant == "dd":
        hard = P.map_bits(P.demap_bits(zeq, mod), mod)
        e = np.angle(zeq * np.conj(hard))
        sm = ndimage.uniform_filter1d(np.unwrap(e), size=129, mode="nearest")
        zeq = zeq * np.exp(-1j * sm)
    return zeq



def demod_packet(M: Matched, pred: int, nbytes: int, mod: str, cfo: float, radius: int,
                 known_raw: bytes | None = None, collect_16qam: bool = False):
    """Locate and demodulate one Format-A packet slot.  Returns dict or None (no header found).
    known_raw (optional): the exact transmitted packet bytes (sounding packets).  When given, the result
    also carries "evm_known2", the mean squared error against the KNOWN symbols (no decision errors).
    collect_16qam (optional, 16-QAM data slots only): when no variant passes CRC, the independently equalised
    symbols are returned in res["soft16"] (in memory only) for repetition combining."""
    hdr, trl = refs(mod)
    loc = locate(M, pred, hdr, cfo, radius)
    if loc is None:
        return None
    pos, mu, score, off = loc
    if score < MIN_HDR_SCORE:
        return {"ok": False, "score": score, "offset": off, "mu": mu, "found": False}
    nsym = P.symbols_per_bytes(nbytes, mod)
    z = sample_at(M, pos, mu, nsym)
    if z is None:
        return None
    residual_cfo = cfo - M.cfo_correction
    z = z * np.exp(-2j * np.pi * residual_cfo * (SPS * np.arange(nsym) + mu) / RATE).astype(np.complex64)
    nh, nt = len(hdr), len(trl)
    g0 = np.vdot(hdr, z[:nh]) / np.vdot(hdr, hdr).real
    g1 = np.vdot(trl, z[nsym - nt:]) / np.vdot(trl, trl).real
    if abs(g0) < 1e-9 or abs(g1) < 1e-9:
        return {"ok": False, "score": score, "offset": off, "mu": mu, "found": True}
    res = {"ok": False, "score": score, "offset": off, "mu": mu, "found": True, "mod": mod}
    # A packet whose trailer is much weaker/stronger than its header was cut off (burst end / capture end)
    # or hit by an impulse: its BER / EVM would be meaningless as a CHANNEL measurement.
    ratio = float(abs(g1) / abs(g0))
    res["gain_ratio"] = ratio
    res["complete"] = bool(GAIN_RATIO_MIN <= ratio <= 1.0 / GAIN_RATIO_MIN)
    first = True
    soft16 = []
    for variant in ("twopoint", "header", "dd"):
        zeq = _equalise(z, mod, variant, g0, g1, nh, nt)
        bits = P.demap_bits(zeq, mod)
        if first:
            hard = P.map_bits(bits, mod)
            res["evm2"] = float(np.mean(np.abs(zeq - hard) ** 2))
            if known_raw is not None and len(known_raw) == nbytes:
                ksym = P.bytes_to_symbols(known_raw, mod)
                if len(ksym) == len(zeq):
                    res["evm_known2"] = float(np.mean(np.abs(zeq - ksym) ** 2))
            res["nsym"] = nsym
            res["bits_first"] = bits
            first = False
        # Optional 16-QAM-only soft-symbol recovery.  The hard-decision path above stays first and unchanged.
        # Independently equalised copies are kept only while the individual CRC fails; a cut-off packet
        # (burst end / capture end) is never kept.
        if collect_16qam and mod == "16QAM" and res["complete"] and variant in ("twopoint", "header"):
            if np.all(np.isfinite(zeq)):
                quality = (float(np.mean(np.abs(zeq[:nh] - hdr) ** 2)) +
                           float(np.mean(np.abs(zeq[-nt:] - trl) ** 2))) / 2.0
                if np.isfinite(quality):
                    soft16.append((variant, quality, np.asarray(zeq, np.complex64)))
        raw = np.packbits(bits).tobytes()[:nbytes]       # drop the on-air pad bytes (64-QAM)
        pk = P.extract_packet(raw, exact_len=nbytes)
        if pk is not None:
            res.update(ok=True, ident=pk[0], payload=pk[1], variant=variant)
            return res
    if soft16:
        res["soft16"] = soft16      # private, in-memory only; CRC was not valid on any variant
    return res


def packet_bit_errors(res, expected_raw: bytes):
    """Bit errors of the first-variant decisions against the known transmitted packet bytes."""
    eb = P.bytes_to_bits(expected_raw)
    return int(np.count_nonzero(res["bits_first"][:len(eb)] != eb)), len(eb)


# ---------------------------------------------------------------- pilot handling
def locate_pilot(rx, approx: int, window: int, cfo: float):
    """Fine-locate the pilot near approx (rx index of TX sample 0).  Returns (anchor, quality)."""
    pw = pilot_wave()
    L = 8192
    ref = pw[core.HEADER_SKIP:core.HEADER_SKIP + L]
    lo = approx + core.HEADER_SKIP - window
    hi = approx + core.HEADER_SKIP + window + L
    if lo < 0 or hi > len(rx):
        return None
    seg = np.asarray(rx[lo:hi], np.complex64)
    seg = seg * np.exp(-2j * np.pi * cfo * np.arange(len(seg)) / RATE).astype(np.complex64)
    corr = signal.fftconvolve(seg, np.conj(ref[::-1]), mode="valid")
    mag = np.abs(corr)
    k = int(np.argmax(mag))
    q = float(mag[k] / (np.linalg.norm(ref) * max(np.linalg.norm(seg[k:k + L]), 1e-12)))
    return approx - window + k, q


def estimate_cfo_at(rx, anchor: int, hint: float | None = None):
    try:
        f, coh = core.estimate_cfo(rx, pilot_wave(), anchor + core.HEADER_SKIP, RATE)
    except (ValueError, IndexError):
        return hint, 0.0
    if coh <= 0.35:
        fit = _local_pilot_fit(rx, pilot_wave(), anchor + core.HEADER_SKIP, 8192)
        if fit is not None and fit[1] > 0.55:
            f, coh = fit
    if coh > 0.35 and (hint is None or abs(f - hint) < 400):
        return f, coh
    return (hint if hint is not None else f), coh


def pilot_stats(M: Matched, anchor: int, cfo: float):
    """Pilot-based SNR (per-symbol Es/N0 in dB) and received amplitude, or None."""
    s = spec.pilot_symbols()
    loc = locate(M, anchor + DELAY, s[:512], cfo, 6)
    if loc is None:
        return None
    pos, mu, score, _ = loc
    n = len(s)
    z = sample_at(M, pos, mu, n)
    if z is None:
        return None
    residual_cfo = cfo - M.cfo_correction
    z = z * np.exp(-2j * np.pi * residual_cfo * (SPS * np.arange(n) + mu) / RATE).astype(np.complex64)
    sig = noise = 0.0
    nb = 10
    for b in range(nb):
        sl = slice(b * n // nb, (b + 1) * n // nb)
        g = np.vdot(s[sl], z[sl]) / np.vdot(s[sl], s[sl]).real
        r = z[sl] - g * s[sl]
        sig += abs(g) ** 2
        noise += float(np.mean(np.abs(r) ** 2))
    sig /= nb
    noise = max(noise / nb, 1e-30)
    snr = float(10 * np.log10(max(sig, 1e-30) / noise))
    # snr_db == esn0_db: per-symbol Es/N0 after the matched filter (SNR in the 1 MHz sample bandwidth is
    # Es/N0 - 10*log10(SPS) = Es/N0 - 6.02 dB).  "valid" is False when the pilot correlation is weak.
    valid = bool(np.isfinite(snr) and score >= PILOT_MIN_SCORE and sig > 1e-18)
    return {"snr_db": snr, "esn0_db": snr, "amp": float(np.sqrt(sig)), "score": score, "valid": valid}


def frame_level(rx, lo: int, hi: int):
    """RMS, peak and clipped fraction of the REAL received I/Q in rx[lo:hi] (chunked), or None.
    rms_dbfs / peak are relative to full scale 1.0; clip_frac = fraction of samples with |I| or |Q| >= CLIP_LEVEL."""
    lo, hi = max(0, int(lo)), min(len(rx), int(hi))
    if hi - lo < 1000:
        return None
    n = hi - lo
    acc = 0.0
    peak = 0.0
    rail = 0.0
    clipped = 0
    step = 1 << 21
    for a in range(lo, hi, step):
        seg = np.asarray(rx[a:min(hi, a + step)], np.complex64)
        i, q = np.abs(seg.real), np.abs(seg.imag)
        acc += float(np.sum(i.astype(np.float64) ** 2 + q.astype(np.float64) ** 2))
        peak = max(peak, float(np.max(np.abs(seg))))
        rail = max(rail, float(max(np.max(i), np.max(q))))
        clipped += int(np.count_nonzero((i >= CLIP_LEVEL) | (q >= CLIP_LEVEL)))
    rms = float(np.sqrt(acc / n))
    return {"rms": rms, "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))), "peak": peak,
            "rail_peak": rail, "clip_frac": clipped / n, "n": n}


# ---------------------------------------------------------------- robust multimedia pilot acquisition
# Leave the original BPSK decoder core unchanged.  Unlike the legacy BPSK frame,
# the multimedia frame carries its own metadata; we can verify a candidate with
# the in-band metadata CRC and refuse to write unless the full SHA-256 matches.
# The legacy estimate_cfo() searches only +/-20 kHz and coherently integrates 32k
# samples.  Either a larger CFO or a mid-pilot sample discontinuity can make
# its 32k coherence small despite an excellent 4k differential pilot peak.

def correlation_candidates_mm(rx, tx, limit: int = 40):
    """Original differential pilot search with stable energy normalization.

    In a zero-power/quiet interval, FFT roundoff can create absurd scores >1
    in the old implementation.  Set the minimum window energy relative to the
    strongest local window.  Preserve the same 4-sample differential detector.
    """
    h, nref, lag = core.HEADER_SKIP, core.PILOT_SEARCH_SAMPLES, 4
    if len(tx) < h + nref or len(rx) < nref:
        return []
    ref = np.asarray(tx[h:h + nref], np.complex64)
    dref = ref[lag:] * np.conj(ref[:-lag])
    ker = np.conj(dref[::-1])
    ep = float(np.vdot(dref, dref).real)
    result = []
    for lo in range(0, len(rx) - len(ref) + 1, core.BLOCK_SAMPLES):
        hi = min(len(rx), lo + core.BLOCK_SAMPLES + len(ref) - 1)
        seg = np.asarray(rx[lo:hi], np.complex64)
        diff = seg[lag:] * np.conj(seg[:-lag])
        if len(diff) < len(dref):
            continue
        cc = signal.fftconvolve(diff, ker, mode='valid')
        power = np.abs(diff).astype(np.float64) ** 2
        sums = np.empty(len(power) + 1, np.float64)
        sums[0] = 0
        np.cumsum(power, out=sums[1:])
        energy = sums[len(dref):] - sums[:-len(dref)]
        floor = max(1e-15, float(np.max(energy)) * 1e-8)
        score = (np.abs(cc) ** 2) / (np.maximum(energy, floor) * ep)
        valid = min(core.BLOCK_SAMPLES, len(rx) - len(ref) + 1 - lo)
        score = score[:valid]
        if len(score):
            at = int(np.argmax(score))
            result.append((float(score[at]), lo + at))
    result.sort(reverse=True)
    kept = []
    for score, position in result:
        if all(abs(position - p) > 2000 for _, p in kept):
            kept.append((score, position))
        if len(kept) >= limit:
            break
    return kept


def _local_pilot_fit(rx, pw, at: int, n: int, max_hz: float = 120000.0):
    """Return (CFO, normalized coherence) of one contiguous known-pilot window.

    In contrast to the original algorithm, search the CFO across +/-120 kHz.
    Never trust this by itself: all candidate frames still require a genuine
    CRC-valid in-band metadata packet, CRC-valid file packets, and full SHA-256.
    """
    h = core.HEADER_SKIP
    if at < 0 or at + n > len(rx) or h + n > len(pw):
        return None
    ref = np.asarray(pw[h:h + n], dtype=np.complex128)
    obs = np.asarray(rx[at:at + n], dtype=np.complex128)
    product = obs * np.conj(ref)
    nfft = sfft.next_fast_len(n * 8)
    sp = sfft.fft(product, nfft)
    freq = sfft.fftfreq(nfft, 1 / RATE)
    allowed = np.flatnonzero(np.abs(freq) <= max_hz)
    if not len(allowed):
        return None
    top = int(allowed[np.argmax(np.abs(sp[allowed]))])
    coarse = float(freq[top])
    step = RATE / nfft
    times = np.arange(n, dtype=np.float64) / RATE

    def quality(f):
        return abs(np.sum(product * np.exp(-2j * np.pi * f * times))) ** 2

    fit = optimize.minimize_scalar(lambda f: -quality(f),
                                   bounds=(coarse - 2 * step, coarse + 2 * step),
                                   method='bounded', options={'xatol': 1e-3})
    cfo = float(fit.x)
    coh = float(quality(cfo) / max(np.vdot(ref, ref).real * np.vdot(obs, obs).real, 1e-20))
    return cfo, coh


def _end_pilot_anchor(rx, pw, initial_anchor: int, cfo: float, window: int = 2048):
    """Locate the *end* of the pilot to survive a dropped/inserted sample block.

    A late pilot reference is independent of the 4k section used for acquisition.
    Returns (metadata_anchor, quality) or None.  A moved anchor must pass the
    normal metadata CRC before any packet is processed.
    """
    length = 8192
    ref_off = len(pw) - length - 256
    ref = np.asarray(pw[ref_off:ref_off + length], dtype=np.complex64)
    expected = initial_anchor + ref_off
    lo = max(0, expected - window)
    hi = min(len(rx), expected + window + length)
    if hi - lo < length:
        return None
    seg = np.asarray(rx[lo:hi], dtype=np.complex64)
    seg = seg * np.exp(-2j * np.pi * cfo * np.arange(len(seg)) / RATE).astype(np.complex64)
    corr = signal.fftconvolve(seg, np.conj(ref[::-1]), mode='valid')
    # Efficient, correctly normalized coherence at every candidate location.
    pwr = np.abs(seg).astype(np.float64) ** 2
    prefix = np.empty(len(pwr) + 1, np.float64)
    prefix[0] = 0.0
    np.cumsum(pwr, out=prefix[1:])
    energies = prefix[length:] - prefix[:-length]
    scores = np.abs(corr) / np.maximum(np.sqrt(energies) * np.linalg.norm(ref), 1e-12)
    ix = int(np.argmax(scores))
    return lo + ix - ref_off, float(scores[ix])


def acquire_pilot_mm(rx, pw, cand, force_fallback: bool = False):
    """Return plausible (frame_start, CFO, coherence, label) candidates.

    Try the original proven synchronizer first; after it rejects a high-scoring
    differential peak, try wide-CFO and *short* coherent acquisition.  Do not
    bypass metadata CRC; the caller decides which candidate is a real frame.
    """
    candidates = []
    try:
        anchor, cfo, coh, _ = core.optimize_start(rx, pw, [cand], RATE)
        candidates.append((anchor, cfo, coh, 'legacy-coherent'))
    except (RuntimeError, ValueError):
        pass
    if cand[0] < core.MIN_PILOT_SCORE or (candidates and not force_fallback):
        return candidates
    # Prefer a full-pilot coherent fit when the existing +/-20k estimator fails.
    trial = []
    for delta in range(-2, 3):
        at = cand[1] + delta
        fit = _local_pilot_fit(rx, pw, at, min(32000, len(pw) - core.HEADER_SKIP))
        if fit is not None:
            trial.append((fit[1], fit[0], at))
    if trial:
        coh, cfo, at = max(trial)
        if coh >= 0.30:
            candidate = (at - core.HEADER_SKIP, cfo, coh, 'wide-cfo-32k')
            if not any(abs(candidate[0] - t[0]) <= 2 and abs(candidate[1] - t[1]) < 2 for t in candidates):
                candidates.append(candidate)
    # Last-resort *short* coherent validation, followed by an independent
    # tail-pilot match that corrects frame starts if samples were lost mid-pilot.
    trial = []
    for delta in range(-2, 3):
        at = cand[1] + delta
        fit = _local_pilot_fit(rx, pw, at, 4096)
        if fit is not None:
            trial.append((fit[1], fit[0], at))
    if trial:
        coh, cfo, at = max(trial)
        if coh >= 0.55:
            initial = at - core.HEADER_SKIP
            tail = _end_pilot_anchor(rx, pw, initial, cfo)
            if tail is not None and tail[1] >= 0.50:
                corrected = tail[0]
                # Re-estimate CFO from the stable late pilot; a dropped sample
                # region invalidates the phase continuity of the full 32k span.
                tail_sample_start = corrected + len(pw) - 8192 - 256
                # Receiver data may contain a TX discontinuity; taking the
                # phase slope over the contiguous tail avoids that interval.
                late_ref = np.asarray(pw[len(pw) - 8192 - 256:len(pw) - 256], np.complex128)
                late_obs = np.asarray(rx[tail_sample_start:tail_sample_start + len(late_ref)], np.complex128)
                if len(late_obs) == len(late_ref):
                    product = late_obs * np.conj(late_ref)
                    nfft = sfft.next_fast_len(len(product) * 8)
                    spectrum = sfft.fft(product, nfft)
                    hz = sfft.fftfreq(nfft, 1 / RATE)
                    admissible = np.flatnonzero(np.abs(hz - cfo) < 1000)
                    if len(admissible):
                        idx = int(admissible[np.argmax(np.abs(spectrum[admissible]))])
                        coarse = float(hz[idx]); step = RATE / nfft
                        t = np.arange(len(product)) / RATE
                        fit2 = optimize.minimize_scalar(
                            lambda f: -abs(np.sum(product * np.exp(-2j * np.pi * f * t))) ** 2,
                            bounds=(coarse - 2 * step, coarse + 2 * step), method='bounded',
                            options={'xatol': 1e-3})
                        cfo = float(fit2.x)
                candidates.append((corrected, cfo, min(coh, tail[1]), 'short-pilot-tail-resync'))
            elif coh >= 0.70:
                candidates.append((initial, cfo, coh, 'short-pilot-no-tail'))
    return candidates


# ---------------------------------------------------------------- cycle / capture decoding
def _new_sound():
    return {m: {"n": 0, "ok": 0, "bit_err": 0, "bits": 0, "evm2": 0.0, "nsym": 0,
                "det": 0, "evm_known": 0.0, "evm_known_n": 0} for m in P.MODS}


def _robust_meta_combine(M: Matched, anchor: int, cfo: float, radius: int = 24):
    """Recover *identical* in-band BPSK metadata replicas after RF impulse bursts.

    Read only the pilot and the four metadata replicas around this candidate.
    Samples in a burst can be tens/hundreds of times stronger than the ordinary
    pilot, so blank ONLY grossly overpowered samples in this LOCAL region.
    Then align each replica independently and combine its BPSK soft bits using
    the median or mean.  Metadata is returned only if the ORIGINAL Format-A
    packet CRC and complete protocol validation both pass.

    No TX file, manifest, cached packets or other side information is used.
    The original receiver file and full IQ data are not changed.
    """
    anchor = int(anchor)
    lo = max(0, anchor - 64)
    meta_symbols = P.PILOT_SYMBOLS + P.META_REPEATS * P.PACKET_BYTES * 8
    hi = anchor + meta_symbols * SPS + DELAY + radius + 16
    if anchor < 0 or hi > len(M.rx):
        return None
    # Robust scale from the initial, known pilot section.  This segment is
    # never used as a 'known data bit' for decoding metadata; only its amplitude.
    lo_ref = anchor + core.HEADER_SKIP
    hi_ref = lo_ref + 4096
    if hi_ref > len(M.rx):
        return None
    baseline = float(np.median(np.abs(np.asarray(M.rx[lo_ref:hi_ref]))))
    if not np.isfinite(baseline) or baseline < 1e-12:
        return None
    seg = np.asarray(M.rx[lo:hi], dtype=np.complex64).copy()
    # Burst blanking: 4x normal pilot amplitude.  Repeated packets carry
    # complementary clean regions, so blanking does not need interpolation.
    seg[np.abs(seg) > 4.0 * baseline] = 0.0
    view = Matched(seg)
    view.set_cfo(cfo)
    hdr, trl = refs('BPSK')
    nbits = P.PACKET_BYTES * 8
    k = np.arange(nbits, dtype=np.float64)
    decisions = []

    def _median_complex(a):
        return complex(np.median(a.real), np.median(a.imag))

    for i in range(P.META_REPEATS):
        sym = P.PILOT_SYMBOLS + i * P.PACKET_BYTES * 8
        pred = anchor - lo + sym * SPS + DELAY
        hit = locate(view, pred, hdr, cfo, radius)
        if hit is None or hit[2] < 0.12:
            continue
        pos, mu, score, off = hit
        z = sample_at(view, pos, mu, nbits)
        if z is None:
            continue
        residual = cfo - view.cfo_correction
        z = z * np.exp(-2j * np.pi * residual * (SPS * k + mu) / RATE)
        g0 = _median_complex(z[:len(hdr)] * hdr.conj())
        g1 = _median_complex(z[-len(trl):] * trl.conj())
        if abs(g0) < 1e-10:
            continue
        # A corrupted header or trailer may yield a bad channel estimate in one
        # replica; other independent replicas can outvote it.
        for variant in ('twopoint', 'header'):
            if variant == 'twopoint' and abs(g1) < 1e-10:
                continue
            equalized = _equalise(z, 'BPSK', variant, g0, g1, len(hdr), len(trl))
            soft = np.clip(equalized.real, -2.0, 2.0).astype(np.float32)
            if np.all(np.isfinite(soft)):
                decisions.append((i, variant, soft))

    if not decisions:
        return None

    def _check(soft):
        raw = np.packbits((soft < 0).astype(np.uint8)).tobytes()
        pk = P.extract_packet(raw, exact_len=P.PACKET_BYTES)
        if pk is None or pk[0] != P.META_ID:
            return None
        return P.validate_info(P.unpack_blob(pk[1]))

    # Prefer one equalization choice for all replicas.  Some metadata bursts
    # damage the trailer, so also try header-only estimates if necessary.
    for variant in ('twopoint', 'header'):
        arr = [soft for _,v,soft in decisions if v == variant]
        if len(arr) < 2:
            continue
        data = np.stack(arr)
        for agg in (np.median(data, axis=0), np.mean(data, axis=0)):
            info = _check(agg)
            if info is not None:
                return info
    return None


def read_meta(M: Matched, anchor: int, cfo: float, radius: int = 24):
    """Read BPSK in-band metadata; combine replicas only if individual CRC fails."""
    M.set_cfo(cfo)
    for i in range(P.META_REPEATS):
        sym = P.PILOT_SYMBOLS + i * P.PACKET_BYTES * 8
        r = demod_packet(M, anchor + sym * SPS + DELAY,
                         P.PACKET_BYTES, 'BPSK', cfo, radius)
        if r and r.get('ok') and r['ident'] == P.META_ID:
            info = P.validate_info(P.unpack_blob(r['payload']))
            if info is not None:
                return info
    return _robust_meta_combine(M, anchor, cfo, radius)


_SOFT16 = {"bytes": 0, "dropped": 0}     # memory book-keeping for the current decode_capture() call


def decode_cycle(M: Matched, rx, info: dict, base: int, cfo: float, radius: int):
    """Decode sounding + data slots of one frame repetition starting at rx sample `base`."""
    M.set_cfo(cfo)
    items, total = P.plan(info)
    out = {"base": base, "cfo": cfo, "sound": _new_sound(), "packets": {}, "data_slots": 0,
           "data_ok": 0, "info": info}
    ps = pilot_stats(M, base, cfo)
    if ps:
        out["pilot_score"] = ps["score"]
        out["amp"] = ps["amp"]
        if ps["valid"]:
            out["snr_db"] = ps["snr_db"]          # key present only when the pilot Es/N0 is trustworthy
    out["level"] = frame_level(rx, base, base + total * SPS)
    trk = 0
    n_last = info["packets"] - 1
    data_slot_index = -1
    if info["mod"] == "16QAM":
        out["soft16"] = []
    for role, mod, nb, sym, pid in items:
        if role == "data":
            data_slot_index += 1
        if role == "meta":
            continue
        pred = base + sym * SPS + DELAY + trk
        end = pred + P.symbols_per_bytes(nb, mod) * SPS + radius + 16
        if pred - radius - 8 < 0 or end >= len(rx):
            continue
        exp_payload = P.sound_payload(pid) if role == "sound" else None
        known_raw = P.packet_bytes(pid, exp_payload) if role == "sound" else None
        r = demod_packet(M, pred, nb, mod, cfo, radius, known_raw=known_raw,
                         collect_16qam=(role == "data" and mod == "16QAM"))
        if role == "data":
            out["data_slots"] += 1
        if r is None:
            continue
        if r.get("found") and r["score"] >= TRACK_SCORE:
            trk += r["offset"]
        if role == "sound":
            if r.get("found") and not r.get("complete", True):
                continue            # signal ended inside this sounding packet: not a channel measurement
            st = out["sound"][mod]
            st["n"] += 1
            if r.get("found"):
                st["det"] += 1
            if "bits_first" in r:
                be, nbits = packet_bit_errors(r, known_raw)
                st["bit_err"] += be
                st["bits"] += nbits
                st["evm2"] += r["evm2"]
                st["nsym"] += 1
                if "evm_known2" in r:
                    st["evm_known"] += r["evm_known2"]
                    st["evm_known_n"] += 1
            if r.get("ok") and r["ident"] == pid and r["payload"] == exp_payload:
                st["ok"] += 1
        else:
            if "soft16" in r and "soft16" in out:
                nbytes_soft = sum(v[2].nbytes for v in r["soft16"])
                if _SOFT16["bytes"] + nbytes_soft <= SOFT16_BUDGET_BYTES:
                    _SOFT16["bytes"] += nbytes_soft
                    out["soft16"].append((data_slot_index, nb, r["score"], r["soft16"]))
                else:
                    _SOFT16["dropped"] += 1
            if r.get("ok"):
                k = r["ident"]
                want = P.last_payload_size(info) if k == n_last else P.MAX_PAYLOAD
                if 0 <= k < info["packets"] and len(r["payload"]) == want:
                    out["packets"][k] = r["payload"]
                    out["data_ok"] += 1
    return out


# ---------------------------------------------------------------- 16-QAM robust repetition recovery
# Packet copies in a fixed TX frame are identical. Group only within the SAME
# RF session, frame sequence and physical slot; adaptive retransmission frames
# may put different packet ids in the same slot, so mixing across sequences is
# specifically forbidden. The Format-A CRC and file SHA remain mandatory.

def _combine_16qam_one_capture(cycles, log=None, extra=None):
    """cycles: kept repetitions (their "packets" receive recovered packets).  extra: repetitions that were dropped
    from the statistics (unverified pilot, no CRC pass) - only their soft symbols are used, as more copies."""
    log = log or (lambda *_: None)
    groups = defaultdict(list)
    owners = {}
    sinks = {}
    for cyc in list(cycles) + list(extra or []):
        info = cyc["info"]
        if info["mod"] != "16QAM":
            continue
        for slot, nb, score, variants in cyc.pop("soft16", []):
            key = (info["sess"], info["tx_seq"], int(slot), int(nb))
            owners.setdefault(key, cyc)
            sinks.setdefault(key, next((c for c in cycles if c["info"]["sess"] == info["sess"]
                                        and c["info"]["tx_seq"] == info["tx_seq"]),
                                       next((c for c in cycles if c["info"]["sess"] == info["sess"]), None)))
            for variant, quality, eq in variants:
                if score >= MIN_HDR_SCORE and np.isfinite(quality) and quality < 2.0:
                    groups[(key, variant)].append((float(quality), float(score),
                                                   int(cyc["base"]), eq))

    recovered = 0
    for key in list(owners):
        info = owners[key]["info"]
        nb = key[3]
        want_last = P.last_payload_size(info)
        expected_payload_len = nb - P.OVERHEAD
        if expected_payload_len not in (P.MAX_PAYLOAD, want_last):
            continue
        completed = False
        for variant in ("twopoint", "header"):
            candidates = groups.get((key, variant), [])
            if len(candidates) < 2:
                continue
            # Do not count the same radio samples twice when two pilot candidates
            # decoded an overlapping frame. A genuine repetition is separate by
            # much more than 1/2 of the number of samples in one packet.
            candidates.sort(key=lambda x: (x[0], -x[1]))
            unique = []
            for candidate in candidates:
                if all(abs(candidate[2] - seen[2]) > 2 * nb * SPS for seen in unique):
                    unique.append(candidate)
                if len(unique) == 40:
                    break
            if len(unique) < 2:
                continue
            data = np.stack([v[3] for v in unique], axis=0)
            q = np.asarray([v[0] for v in unique], np.float64)
            w = 1.0 / np.clip(q, 0.005, 1.0)
            w = np.minimum(w, max(1.0, float(np.median(w))) * 4.0)
            sums = np.cumsum(data * w[:, None], axis=0, dtype=np.complex128)
            wsum = np.cumsum(w)

            def accept(eq):
                raw = np.packbits(P.demap_bits(eq, "16QAM")).tobytes()[:nb]
                pkt = P.extract_packet(raw, exact_len=nb)
                if pkt is None:
                    return False
                pid, payload = pkt
                if not (0 <= pid < info["packets"] and len(payload) == expected_payload_len):
                    return False
                # A packet from the same file can be added only after its own
                # CRC has passed. RxSession later verifies the entire SHA-256.
                sink = sinks.get(key)
                if sink is None:
                    return False
                sink["packets"][pid] = payload
                return True

            # First try low-complexity weighted soft combining. When a few body
            # symbols contain extreme RF bursts, use a per-symbol median and a
            # trimmed mean as robust fallbacks. No decoded hard bit voting.
            for n in (2, 3, 4, 6, 8, 12, 16, 24, 32, 40):
                if n > len(unique):
                    continue
                if accept(sums[n - 1] / wsum[n - 1]):
                    completed = True
                    break
                if n >= 3:
                    block = data[:n]
                    median = (np.median(block.real, axis=0) +
                              1j * np.median(block.imag, axis=0))
                    if accept(median):
                        completed = True
                        break
                    if n >= 6:
                        # Trim the largest 20% outliers independently at each
                        # symbol position (bursts damage only a short interval).
                        distances = np.abs(block - median)
                        nkeep = n - max(1, n // 5)
                        take = np.argpartition(distances, nkeep - 1, axis=0)[:nkeep]
                        robust = np.mean(np.take_along_axis(block, take, axis=0), axis=0)
                        if accept(robust):
                            completed = True
                            break
            if completed:
                recovered += 1
                break

    for cyc in list(cycles) + list(extra or []):
        cyc.pop("soft16", None)      # free the equalised copies
    if recovered:
        log(f"  16-QAM repetition combining: {recovered} additional CRC-verified packet(s)")
    return recovered



# ---------------------------------------------------------------- incremental 16-QAM-only recovery
# Original per-capture decoder and the BPSK/QPSK/64-QAM paths stay unchanged.
# A 24 s capture can decode 99% of a noisy 16-QAM image yet consistently miss
# different packets each time.  The old combiner discarded every CRC-failed
# packet's soft symbols at the end of EACH capture, losing most of the RF
# redundancy across captures.  Here we keep only compact equalised summaries
# from successive captures of the SAME full-file frame, and try CRC-checked
# incremental combining.  No new on-air fields and no transmitter change.
#
# Safety: cross-capture grouping is allowed ONLY when slots == packets: the
# transmitter must then send all packet IDs in sorted order, so slot j is
# unambiguously packet ID j.  A closed-loop subset/repair frame can put any ID
# in a slot and is NEVER mixed across captures.  Session SHA prefix, TX sequence,
# packet slot, byte length and equaliser variant are all keyed separately.
# An accepted result must pass Format-A guards/preamble/CRC and exact slot ID;
# RxSession still validates the complete file SHA-256 before saving.
CROSS16_MAX_CAPTURES = 12
CROSS16_MAX_MEMORY = 110_000_000
_CROSS16 = {"identity": None, "groups": {}, "bytes": 0, "capture": 0}


def _cross16_summaries(cycles, extra):
    """Select at most one robust summary of each (session, seq, slot, variant) per capture.

    A per-capture summary is a soft-symbol estimate from distinct RF frame
    repetitions, NOT hard bits.  Preserve independent twopoint/header
    equalisation; never merge them as independent evidence.
    """
    groups = defaultdict(list)
    owners = {}
    for cyc in list(cycles) + list(extra or []):
        info = cyc["info"]
        if info["mod"] != "16QAM" or info["slots"] != info["packets"]:
            continue
        for slot, nb, score, variants in cyc.get("soft16", ()):
            key = (info["sess"], info["tx_seq"], info["sha256"], int(slot), int(nb))
            owners[key] = info
            for variant, quality, z in variants:
                if (variant in ("twopoint", "header") and score >= MIN_HDR_SCORE and
                        np.isfinite(quality) and quality < 2.0 and np.all(np.isfinite(z))):
                    groups[(key, variant)].append((float(quality), float(score), int(cyc["base"]), z))
    summaries = {}
    for group_key, pool in groups.items():
        pool.sort(key=lambda v: (v[0], -v[1]))
        unique = []
        nb = group_key[0][4]
        for c in pool:
            if all(abs(c[2] - old[2]) > 2 * nb * SPS for old in unique):
                unique.append(c)
            if len(unique) == 40:
                break
        if not unique:
            continue
        data = np.stack([x[3] for x in unique])
        qs = np.array([x[0] for x in unique], np.float64)
        weights = np.minimum(1.0 / np.clip(qs, 0.005, 1.0),
                             np.median(1.0 / np.clip(qs, 0.005, 1.0)) * 4.0)
        avg = np.average(data, axis=0, weights=weights)
        if len(unique) >= 6:
            # Outlier rejection is per SYMBOL: a short interference burst may
            # corrupt different intervals in different repetitions.
            med = np.median(data.real, axis=0) + 1j * np.median(data.imag, axis=0)
            keep_n = len(unique) - max(1, len(unique) // 5)
            indices = np.argpartition(abs(data - med), keep_n - 1, axis=0)[:keep_n]
            avg = np.mean(np.take_along_axis(data, indices, axis=0), axis=0)
        summaries[group_key] = (np.asarray(avg, np.complex64),
                                float(np.median(qs)), len(unique))
    return summaries, owners


def _cross16_retry(cycles, summaries, owners, log):
    """Combine failed 16-QAM data slots across independent captures, CRC-gated."""
    if not summaries:
        return 0
    state = _CROSS16
    # Use a whole-file SHA, not just its 16-character session shorthand.
    identity = next(iter(summaries))[0][:3]
    if state["identity"] != identity:
        state.update(identity=identity, groups={}, bytes=0, capture=0)
    state["capture"] += 1
    sinks = {}
    for cyc in cycles:
        info = cyc["info"]
        if info["mod"] == "16QAM" and info["slots"] == info["packets"]:
            sinks.setdefault((info["sess"], info["tx_seq"], info["sha256"]), cyc)
    if not sinks:
        return 0
    resolved = {int(pid) for cyc in cycles for pid in cyc["packets"]}
    recovered = 0
    for (pktkey, variant), (symbols, quality, n) in summaries.items():
        sess, seq, sha, slot, nb = pktkey
        sink = sinks.get((sess, seq, sha))
        if sink is None or slot in resolved or not (0 <= slot < sink["info"]["packets"]):
            continue
        # One summary per physical capture per equaliser variant.  Cap both
        # memory and age; a captured waveform is never altered or cached on disk.
        histkey = (pktkey, variant)
        hist = state["groups"].setdefault(histkey, [])
        hist.append((int(state["capture"]), float(quality), int(n), symbols.copy()))
        state["bytes"] += symbols.nbytes
        while len(hist) > CROSS16_MAX_CAPTURES:
            state["bytes"] -= hist.pop(0)[3].nbytes
        if len(hist) < 2:
            continue
        ordered = sorted(hist, key=lambda h: h[1])
        data = np.stack([h[3] for h in ordered])
        qs = np.array([h[1] for h in ordered], dtype=np.float64)
        counts = np.array([min(h[2], 12) for h in ordered], dtype=np.float64)
        w = counts / np.clip(qs, 0.02, 2.0)
        w = np.minimum(w, np.median(w) * 4)
        sums = np.cumsum(data * w[:, None], axis=0, dtype=np.complex128)
        wsum = np.cumsum(w)

        def check(eq):
            raw = np.packbits(P.demap_bits(eq, "16QAM")).tobytes()[:nb]
            pkt = P.extract_packet(raw, exact_len=nb)
            if pkt is None or pkt[0] != slot:  # exact packet ID, NOT any valid CRC
                return False
            want = (P.last_payload_size(sink["info"]) if slot == sink["info"]["packets"] - 1
                    else P.MAX_PAYLOAD)
            if len(pkt[1]) != want:
                return False
            sink["packets"][slot] = pkt[1]
            return True

        for k in range(2, len(ordered) + 1):
            if check(sums[k - 1] / wsum[k - 1]):
                recovered += 1
                resolved.add(slot)
                break
            if k >= 3:
                block = data[:k]
                med = np.median(block.real, axis=0) + 1j * np.median(block.imag, axis=0)
                if check(med):
                    recovered += 1
                    resolved.add(slot)
                    break
                if k >= 5:
                    keep = k - max(1, k // 5)
                    indices = np.argpartition(abs(block - med), keep - 1, axis=0)[:keep]
                    if check(np.mean(np.take_along_axis(block, indices, axis=0), axis=0)):
                        recovered += 1
                        resolved.add(slot)
                        break
        if slot in resolved:
            # Do not keep obsolete soft evidence for a recovered packet.
            for key in tuple(state["groups"]):
                if key[0] == pktkey:
                    state["bytes"] -= sum(v[3].nbytes for v in state["groups"].pop(key))
    # Enforce a global cap as well as a per-packet age cap.
    if state["bytes"] > CROSS16_MAX_MEMORY:
        state.update(groups={}, bytes=0)
        log("  16-QAM soft-history limit reached; cleared old evidence, kept CRC-valid packets")
    if recovered:
        log(f"  16-QAM cross-capture combining: {recovered} more CRC-verified packet(s)")
    return recovered


def _combine_16qam(cycles, log=None, extra=None):
    """Keep legacy per-capture combiner; add incremental multi-capture recovery."""
    log = log or (lambda *_: None)
    # These summaries are made BEFORE the original per-capture combiner releases
    # its temporary soft arrays. The existing decoder statistics stay unchanged.
    pending, owners = _cross16_summaries(cycles, extra)
    first = _combine_16qam_one_capture(cycles, log, extra)
    second = _cross16_retry(cycles, pending, owners, log)
    return first + second


MIN_STAT_CYCLES = 6


def decode_capture(rx, max_frames: int = 3, radius: int = 24, log=None):
    """Decode every complete or partial frame repetition found in a capture (no side information).
    Returns {'cycles': [...], 'frames': n_distinct_frames, 'pilot_found': bool}."""
    log = log or (lambda *_: None)
    rx = rx if isinstance(rx, np.ndarray) else np.asarray(rx)
    res = {"cycles": [], "pilot_found": False, "combined": 0}
    _SOFT16["bytes"] = 0
    _SOFT16["dropped"] = 0
    extra_soft = []          # repetitions dropped from the statistics whose 16-QAM soft copies may still help
    pw = pilot_wave()
    if len(rx) < len(pw):
        return res
    found = correlation_candidates_mm(rx, pw, limit=40)
    if not found or found[0][0] < core.MIN_PILOT_SCORE:
        return res
    res["pilot_found"] = True
    M = Matched(rx)
    covered = []
    frames = 0
    for cand in found:
        if frames >= max_frames:
            break
        if any(abs(cand[1] - c) < 4000 for c in covered):
            continue
        acquisitions = acquire_pilot_mm(rx, pw, cand)
        info = None
        for anch, cf, co, _acq in acquisitions:
            M.estimate_dc(anch)
            info = read_meta(M, anch, cf, radius)
            if info is not None:
                anchor, cfo, coh = anch, cf, co
                log(f"pilot acquired via {_acq}: CFO={cfo:+.1f} Hz, coherence={coh:.3f}")
                break
        if info is None and acquisitions:
            # A good long-pilot coherence does not guarantee that the frame
            # boundary survived an SDR sample discontinuity.  Only pay for
            # the tail resync if in-band metadata did not validate.
            for anch, cf, co, acq in acquire_pilot_mm(rx, pw, cand, force_fallback=True):
                if acq == 'legacy-coherent':
                    continue
                M.estimate_dc(anch)
                info = read_meta(M, anch, cf, radius)
                if info is not None:
                    anchor, cfo, coh = anch, cf, co
                    log(f"pilot acquired via {acq}: CFO={cfo:+.1f} Hz, coherence={coh:.3f}")
                    break
        if info is None:
            continue
        frames += 1
        flen = P.frame_symbols(info) * SPS
        log(f"frame found: {info['name']} mod={info['mod']} slots={info['slots']} seq={info['tx_seq']}")
        # (base, cfo, pilot_verified): only the anchor and repetitions whose pilot was really
        # located are verified; extrapolated guesses are kept for decoding but flagged.
        bases = {0: (anchor, cfo, True)}
        # forward then backward over repetitions, re-locating the pilot each time
        for direction in (1, -1):
            prev_base, prev_cfo, step = anchor, cfo, flen
            while True:
                guess = prev_base + direction * step
                if guess + 2000 < 0 or guess - 2000 > len(rx):
                    break
                loc = locate_pilot(rx, guess, 1200, prev_cfo)
                verified = loc is not None and loc[1] > 0.30
                if verified:
                    nb_, cf_ = loc[0], estimate_cfo_at(rx, loc[0], prev_cfo)[0]
                    step = abs(nb_ - prev_base) if direction == 1 else abs(prev_base - nb_)
                    base_c, cfo_c, rad = nb_, cf_, radius
                else:
                    base_c, cfo_c, rad = guess, prev_cfo, max(radius, 64)
                bases[len(bases) * direction] = (base_c, cfo_c, verified)
                prev_base, prev_cfo = base_c, cfo_c
                if len(bases) > 400:
                    break
        # Every repetition carries the same packets. Once all are CRC-verified and enough copies have been
        # measured for the channel statistics, decode only the last two (they reveal a newer frame).
        ordered = sorted(bases.items())
        have, kept, mixed = set(), 0, False
        for idx, (_, (b, cf, pilot_ok)) in enumerate(ordered):
            if b + flen < -2000 or b > len(rx):
                continue
            covered.append(b + core.HEADER_SKIP)
            if (not mixed and kept >= MIN_STAT_CYCLES and len(have) >= info["slots"]
                    and idx < len(ordered) - 2):
                continue
            cinfo = info
            if b >= 0 and b + (P.PILOT_SYMBOLS + 4 * P.PACKET_BYTES * 8) * SPS < len(rx):
                m2 = read_meta(M, b, cf, radius)
                if m2 is not None:
                    cinfo = m2
                    mixed = mixed or m2["tx_seq"] != info["tx_seq"]
            cyc = decode_cycle(M, rx, cinfo, b, cf, radius if b == anchor else max(radius, 32))
            if not (cyc["data_slots"] or cyc["sound"]["BPSK"]["n"]):
                continue
            if not pilot_ok:
                # D3: a guessed repetition proves nothing by itself (silence/noise before or after a
                # finite transmission also lands here).  Keep it only if a packet in it passed CRC.
                # Its pilot measurement reaches the SNR statistics only if the pilot itself correlates
                # (a real pilot at the very edge of the capture does; a noise or damaged one does not).
                if not (cyc["data_ok"] or any(v["ok"] for v in cyc["sound"].values())):
                    if cyc.get("soft16"):
                        extra_soft.append(cyc)      # soft copies only: never enters SNR / sounding statistics
                    continue
                ps = pilot_stats(M, b, cf)
                if ps is None or ps["score"] < MIN_HDR_SCORE:
                    cyc.pop("snr_db", None)
                    cyc.pop("amp", None)
            cyc["pilot_verified"] = pilot_ok
            res["cycles"].append(cyc)
            have.update(cyc["packets"])
            kept += 1
    res["frames"] = frames
    # 16-QAM repetition combining (extra attempt only; every accepted packet has passed its own CRC32).
    res["combined"] = _combine_16qam(res["cycles"], log, extra_soft)
    for cyc in res["cycles"]:
        cyc.pop("soft16", None)
    if _SOFT16["dropped"]:
        log(f"  16-QAM soft-copy memory limit reached: {_SOFT16['dropped']} packet copies not kept for combining")
    return res


# ---------------------------------------------------------------- feedback: repetition combining
FB_COMBINE_MAX_COPIES = 400          # memory bound: 400 x 8912 complex64 = 28 MB


def _feedback_copy(M: Matched, pred: int, cfo: float, radius: int):
    """Equalised complex BPSK symbols of ONE report copy near rx index `pred`, or None.
    Same processing as demod_packet() 'twopoint' (header correlation, fractional timing, CFO derotation,
    known-guard gain at both ends) but WITHOUT the CRC decision, so that copies can be combined.
    Returns (zeq, offset_from_pred, header_score, quality) ; quality = mean squared error on the known header/trailer."""
    hdr, trl = refs("BPSK")
    loc = locate(M, pred, hdr, cfo, radius)
    if loc is None:
        return None
    pos, mu, score, off = loc
    if score < MIN_HDR_SCORE:
        return None
    nsym = P.symbols_per_bytes(P.PACKET_BYTES, "BPSK")
    z = sample_at(M, pos, mu, nsym)
    if z is None:
        return None
    residual_cfo = cfo - M.cfo_correction
    z = z * np.exp(-2j * np.pi * residual_cfo * (SPS * np.arange(nsym) + mu) / RATE).astype(np.complex64)
    nh, nt = len(hdr), len(trl)
    g0 = np.vdot(hdr, z[:nh]) / np.vdot(hdr, hdr).real
    g1 = np.vdot(trl, z[nsym - nt:]) / np.vdot(trl, trl).real
    if abs(g0) < 1e-9 or abs(g1) < 1e-9:
        return None
    zeq = _equalise(z, "BPSK", "twopoint", g0, g1, nh, nt)
    if not np.all(np.isfinite(zeq)):
        return None
    quality = (float(np.mean(np.abs(zeq[:nh] - hdr) ** 2)) + float(np.mean(np.abs(zeq[-nt:] - trl) ** 2))) / 2.0
    return np.asarray(zeq, np.complex64), off, score, quality


def _report_from_bits(bits):
    """Hard bits -> validated report dict, or None.  ALL original integrity checks apply."""
    raw = np.packbits(np.asarray(bits, np.uint8)).tobytes()[:P.PACKET_BYTES]
    pk = P.extract_packet(raw, exact_len=P.PACKET_BYTES)      # guards + preamble + length + CRC32
    if pk is None or pk[0] != P.FB_ID:
        return None
    return P.validate_report(P.unpack_blob(pk[1]))


def _combine_report_rows(rows, quality):
    """Try to recover one report from many equalised copies of the SAME packet.  Returns report or None.
    Candidate bit-streams: bit-wise majority, impulse-erased clipped soft sum, clipped soft sum; tried on all copies,
    on the better half (by known-symbol error) and on the first / second half in time.  Every candidate must pass
    CRC32 + validate_report; there is no unchecked path."""
    n = len(rows)
    if n == 0:
        return None
    order = np.argsort(quality)
    groups = [np.arange(n)]
    if n >= 6:
        groups.append(np.sort(order[:max(3, n // 2)]))
    if n >= 18:
        groups += [np.arange(n // 2), np.arange(n // 2, n)]
    best = None
    for g in groups:
        r = rows[g]
        s = r.real
        clipped = np.clip(s, -1.5, 1.5)
        med = np.median(np.abs(r), axis=1, keepdims=True)
        erased = np.where(np.abs(r) > 3.0 * med, 0.0, clipped)
        for bits in ((s < 0).mean(axis=0) > 0.5, erased.sum(axis=0) < 0, clipped.sum(axis=0) < 0):
            rep = _report_from_bits(bits)
            if rep is not None and (best is None or rep["seq"] > best["seq"]):
                best = rep
        if best is not None:
            return best
    return None


def _feedback_from_repetitions(rx, M: Matched, anchor: int, cfo: float, radius: int = 24):
    """Collect every report copy of every repeated feedback frame in the capture (frame period = the feedback
    waveform length, 147,200 samples) and combine them.  Returns (report, n_copies) or (None, n_copies)."""
    period = SPS * P.feedback_frame_symbols()
    nsym = P.symbols_per_bytes(P.PACKET_BYTES, "BPSK")
    need = (P.PILOT_SYMBOLS + P.FB_REPEATS * nsym) * SPS + DELAY + radius + 16
    M.estimate_dc(anchor)
    M.set_cfo(cfo)
    rows, qual = [], []
    shift = 0                                   # tracks TX/RX clock drift from period to period
    k = -(int(anchor) // period)
    while True:
        a = int(anchor) + k * period + shift
        k += 1
        if a < 0:
            continue
        if a + need > len(rx):
            break
        moved = None
        for m_ in range(P.FB_REPEATS):
            sym = P.PILOT_SYMBOLS + m_ * nsym
            got = _feedback_copy(M, a + sym * SPS + DELAY, cfo, radius)
            if got is None:
                continue
            rows.append(got[0])
            qual.append(got[3])
            if moved is None and got[2] >= TRACK_SCORE:
                moved = got[1]
        if moved is not None:
            shift += int(moved)
        if len(rows) >= FB_COMBINE_MAX_COPIES:
            break
    if not rows:
        return None, 0
    return _combine_report_rows(np.stack(rows), np.asarray(qual)), len(rows)


def _feedback_first_copy(rx, radius: int = 24):
    """Fast path: stop at the first CRC-valid report in the first 1.5 s of a listen capture."""
    pw = pilot_wave()
    head = rx[:int(1.5 * RATE)]
    if len(head) < len(pw):
        return None
    found = correlation_candidates_mm(head, pw, limit=4)
    if not found or found[0][0] < core.MIN_PILOT_SCORE:
        return None
    M = Matched(head)
    for cand in found:
        for anchor, cfo, _coh, _acq in acquire_pilot_mm(head, pw, cand):
            M.estimate_dc(anchor)
            M.set_cfo(cfo)
            for m in range(P.FB_REPEATS):
                sym = P.PILOT_SYMBOLS + m * P.PACKET_BYTES * 8
                r = demod_packet(M, anchor + sym * SPS + DELAY, P.PACKET_BYTES, "BPSK", cfo, radius)
                if r and r.get("ok") and r["ident"] == P.FB_ID:
                    rep = P.validate_report(P.unpack_blob(r["payload"]))
                    if rep is not None:
                        return rep
    return None


def decode_feedback(rx, radius: int = 24):
    """Find the newest valid reverse-link report in a capture, or None.
    1) original per-copy path (unchanged);  2) if nothing passed CRC: combine all repeated copies in the capture."""
    quick = _feedback_first_copy(rx, radius)
    if quick is not None:
        return quick
    pw = pilot_wave()
    if len(rx) < len(pw):
        return None
    found = correlation_candidates_mm(rx, pw, limit=10)
    if not found or found[0][0] < core.MIN_PILOT_SCORE:
        return None
    M = Matched(rx)
    best = None
    seen = []
    acqs = []
    for cand in found:
        if any(abs(cand[1] - s) < 4000 for s in seen):
            continue
        seen.append(cand[1])
        for anchor, cfo, coh, _acq in acquire_pilot_mm(rx, pw, cand, force_fallback=True):
            acqs.append((coh, anchor, cfo))
            M.estimate_dc(anchor)
            M.set_cfo(cfo)
            for m in range(P.FB_REPEATS):
                sym = P.PILOT_SYMBOLS + m * P.PACKET_BYTES * 8
                r = demod_packet(M, anchor + sym * SPS + DELAY, P.PACKET_BYTES, "BPSK", cfo, radius)
                if r and r.get("ok") and r["ident"] == P.FB_ID:
                    rep = P.validate_report(P.unpack_blob(r["payload"]))
                    if rep is not None and (best is None or rep["seq"] > best["seq"]):
                        best = rep
                    break
    if best is None:
        for rep, _anchor, _cfo, _n in _combined_attempts(rx, M, acqs, radius):
            if rep is not None and (best is None or rep["seq"] > best["seq"]):
                best = rep
    return best


def _combined_attempts(rx, M: Matched, acqs, radius: int):
    """Yield (report|None, anchor, cfo, n_copies) for up to 3 distinct pilot acquisitions, best coherence first."""
    period = SPS * P.feedback_frame_symbols()
    tried = []
    for coh, anchor, cfo in sorted(acqs, key=lambda t: -t[0]):
        ph = int(anchor) % period
        if any(min(abs(ph - t), period - abs(ph - t)) < 200 for t in tried):
            continue
        tried.append(ph)
        rep, n = _feedback_from_repetitions(rx, M, anchor, cfo, radius)
        yield rep, anchor, cfo, n
        if rep is not None or len(tried) >= 3:
            return


def decode_feedback_ex(rx, radius: int = 24):
    """Like decode_feedback() but also measures the REVERSE link.

    Returns None, or {"report": dict, "pilot_valid": bool, "pilot_esn0_db": float|None, "pilot_score": float,
    "cfo_hz": float, "copies_ok": int (of P.FB_REPEATS passing Format-A CRC), "candidates": int,
    "combined": bool, "combined_copies": int}.  "combined" is True when no single copy passed CRC and the report was
    recovered by combining the repeated copies (copies_ok is then 0).  The newest report (highest "seq") wins."""
    pw = pilot_wave()
    if len(rx) < len(pw):
        return None
    found = correlation_candidates_mm(rx, pw, limit=10)
    if not found or found[0][0] < core.MIN_PILOT_SCORE:
        return None
    M = Matched(rx)
    best = None
    seen = []
    tried = 0
    acqs = []
    for cand in found:
        if any(abs(cand[1] - s) < 4000 for s in seen):
            continue
        seen.append(cand[1])
        for anchor, cfo, coh, _acq in acquire_pilot_mm(rx, pw, cand, force_fallback=True):
            tried += 1
            acqs.append((coh, anchor, cfo))
            M.estimate_dc(anchor)
            M.set_cfo(cfo)
            reps = []
            for m in range(P.FB_REPEATS):
                sym = P.PILOT_SYMBOLS + m * P.PACKET_BYTES * 8
                r = demod_packet(M, anchor + sym * SPS + DELAY, P.PACKET_BYTES, "BPSK", cfo, radius)
                if r and r.get("ok") and r["ident"] == P.FB_ID:
                    rep = P.validate_report(P.unpack_blob(r["payload"]))
                    if rep is not None:
                        reps.append(rep)
            if not reps:
                continue
            top = max(reps, key=lambda x: x["seq"])
            if best is None or top["seq"] > best["report"]["seq"]:
                ps = pilot_stats(M, anchor, cfo)
                best = {"report": top, "cfo_hz": float(cfo), "copies_ok": len(reps),
                        "pilot_valid": bool(ps and ps["valid"]),
                        "pilot_esn0_db": float(ps["esn0_db"]) if ps and ps["valid"] else None,
                        "pilot_score": float(ps["score"]) if ps else 0.0,
                        "combined": False, "combined_copies": 0}
            break
    if best is None:
        for rep, anchor, cfo, n in _combined_attempts(rx, M, acqs, radius):
            if rep is not None:
                M.estimate_dc(anchor)
                M.set_cfo(cfo)
                ps = pilot_stats(M, anchor, cfo)
                best = {"report": rep, "cfo_hz": float(cfo), "copies_ok": 0,
                        "pilot_valid": bool(ps and ps["valid"]),
                        "pilot_esn0_db": float(ps["esn0_db"]) if ps and ps["valid"] else None,
                        "pilot_score": float(ps["score"]) if ps else 0.0,
                        "combined": True, "combined_copies": int(n)}
    if best is not None:
        best["candidates"] = tried
    return best
