"""Selectable PHY: waveform "sc" or "ofdm", FEC on or off. BPSK, QPSK and 16-QAM.

"sc" with FEC off is NOT handled here: the original modem stays in charge of it.
Both laptops must select the same pair (ASDR_WAVEFORM, ASDR_FEC).
The reverse feedback link always uses the original single-carrier BPSK frame.
"""
import os
import zlib
import numpy as np
import asdr_mm_modem as D
import asdr_mm_protocol as P
from ext import fec, ofdm

SPS = 4
BPS = {"BPSK": 1, "QPSK": 2, "16QAM": 4}
PRE, PILOT, BLOCK, BURST = 256, 32, 512, 960
_R = np.random.default_rng(90210)
PREAMBLE = (1 - 2 * _R.integers(0, 2, PRE)).astype(np.complex64)
PILOTS = (1 - 2 * _R.integers(0, 2, PILOT)).astype(np.complex64)
OFDM_LEN = len(ofdm.modulate(np.ones(BURST)))


def profile():
    wave = os.environ.get("ASDR_WAVEFORM", "sc").lower()
    if wave not in ("sc", "ofdm"):
        raise ValueError("ASDR_WAVEFORM must be sc or ofdm")
    return wave, os.environ.get("ASDR_FEC", "0") == "1"


def is_legacy():
    return profile() == ("sc", False)


def slot_divisor():
    return 2 if profile()[1] else 1


def _nsym(nbytes, mod, coded):
    if not coded:
        return P.symbols_per_bytes(nbytes, mod)
    n = 2 * ((nbytes + 4) * 8 + fec.K - 1)
    return (n + (-n % BPS[mod])) // BPS[mod]


_PRBS = np.random.default_rng(5150).integers(0, 256, 4096, dtype=np.uint8)


def _whiten(raw):
    """Scrambler: zero padding would otherwise give repetitive symbols and large OFDM peaks."""
    return (np.frombuffer(raw, np.uint8) ^ _PRBS[:len(raw)]).tobytes()


def _map(raw, mod, coded):
    raw = _whiten(raw)
    return fec.protect(raw, mod) if coded else P.bytes_to_symbols(raw, mod)


def _items(info):
    return [it for it in P.plan(info)[0] if it[0] != "meta" and it[1] in BPS]     # no 64-QAM here


def build(info, ids, data):
    """Complex samples of one frame (header twice, then sounding and data packets)."""
    wave, coded = profile()
    head = _map(P.packet_bytes(P.META_ID, P.pack_blob(info)), "BPSK", coded)
    parts, j = [head, head], 0
    for role, mod, _nb, _sym, pid in _items(info):
        if role == "sound":
            raw = P.packet_bytes(pid, P.sound_payload(pid))
        else:
            k, j = sorted(ids)[j], j + 1
            raw = P.packet_bytes(k, data[k * P.MAX_PAYLOAD:(k + 1) * P.MAX_PAYLOAD])
        parts.append(_map(raw, mod, coded))
    stream = np.concatenate(parts).astype(np.complex64)
    pre = D.tx_shape(PREAMBLE, periodic=False) * 2.0          # RMS about 1
    if wave == "sc":
        stream = np.concatenate([stream, np.ones(-len(stream) % BLOCK)])
        blocks = [np.concatenate([PILOTS, b]) for b in stream.reshape(-1, BLOCK)]
        body = D.tx_shape(np.concatenate(blocks + [PILOTS]), periodic=False) * 2.0
    else:
        stream = np.concatenate([stream, np.ones(-len(stream) % BURST)])
        body = np.concatenate([ofdm.modulate(b) for b in stream.reshape(-1, BURST)])
        over = np.abs(body) > 2.5                              # limit peaks
        body[over] *= 2.5 / np.abs(body[over])
    return np.concatenate([pre, body, np.zeros(200)]).astype(np.complex64)


def _xcorr(x, ref):
    """sum_n x[i+n] * conj(ref[n]) by overlap-save FFT."""
    n = 1 << 16
    step = n - len(ref) + 1
    R = np.conj(np.fft.fft(ref, n))
    out = np.empty(max(len(x) - len(ref) + 1, 0), np.complex64)
    for i in range(0, len(out), step):
        seg = np.fft.ifft(np.fft.fft(x[i:i + n], n) * R)[:step]
        out[i:i + step] = seg[:len(out) - i]
    return out


def _find(y):
    """Preamble starts in the matched-filtered capture. Differential correlation is CFO tolerant."""
    d = (y[SPS:] * np.conj(y[:-SPS])).astype(np.complex64)
    ref = np.zeros((PRE - 2) * SPS + 1, np.complex64)
    ref[::SPS] = PREAMBLE[1:] * PREAMBLE[:-1]
    mask = np.zeros(len(ref), np.complex64)
    mask[::SPS] = 1
    c = np.abs(_xcorr(d, ref))
    e = np.abs(_xcorr(np.abs(d).astype(np.complex64), mask))
    if not len(c):
        return []
    metric = c / np.maximum(e, 1e-12)
    metric[e < 0.05 * e.max()] = 0
    hits, out, last = np.flatnonzero(metric > 0.45), [], -1
    for h in hits:
        if h <= last:
            continue
        # first crossing may be a side lobe: take the metric peak of the whole cluster, then refine
        peak = int(h + np.argmax(metric[h:h + PRE * SPS]))
        best, score = peak, -1.0
        for o in range(max(peak - 6, 0), peak + 7):
            z = y[o:o + PRE * SPS:SPS]
            if len(z) < PRE:
                break
            v = np.abs((z * PREAMBLE).reshape(16, -1).sum(1)).sum()      # short segments: CFO tolerant
            if v > score:
                best, score = o, v
        out.append(best)
        last = best + PRE * SPS
    return out


def _cfo(y, at):
    """CFO in radians per sample, from the known preamble."""
    z = y[at:at + PRE * SPS:SPS] * PREAMBLE
    seg = z.reshape(16, -1).sum(1)
    w = np.angle(np.sum(seg[1:] * np.conj(seg[:-1]))) / 16
    z = z * np.exp(-1j * w * np.arange(PRE))
    seg = z.reshape(8, -1).sum(1)
    ph = np.unwrap(np.angle(seg))
    w += np.polyfit(np.arange(8) * 32, ph, 1, w=np.abs(seg))[0]
    return w / SPS


def _sc_symbols(y, at, w, need):
    """Timing-tracked, carrier-tracked, equalised symbols after the preamble -> (symbols, noise_var)."""
    def take(pos, n):
        t = pos + SPS * np.arange(n)
        i = np.floor(t).astype(int)
        if i[0] < 0 or i[-1] + 1 >= len(y):
            return None
        f = t - i
        return (y[i] * (1 - f) + y[i + 1] * f) * np.exp(-1j * w * t)

    pre = take(at, PRE)
    if pre is None:
        return None
    # 7-tap least-squares equaliser trained on the preamble (phase and gain are absorbed)
    taps, mid = 7, 3
    X = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(mid), pre, np.zeros(mid)]), taps)[:PRE]
    eq = np.linalg.solve(X.conj().T @ X + 1e-2 * np.eye(taps), X.conj().T @ PREAMBLE)
    nblk = -(-need // BLOCK)
    span = (PILOT + BLOCK) * SPS
    pos = at + PRE * SPS
    starts, chunks, gains = [], [], []
    for b in range(nblk + 1):
        cand = [take(pos + o, PILOT) for o in (-1, 0, 1)]
        if cand[1] is None:
            return None
        m = [abs(np.vdot(PILOTS, c)) if c is not None else 0 for c in cand]
        den = m[0] - 2 * m[1] + m[2]
        shift = float(np.clip(0.5 * (m[0] - m[2]) / den, -1, 1)) if den < 0 else 0.0
        pos += shift
        n = PILOT + (BLOCK if b < nblk else 0)
        chunk = take(pos - mid * SPS, n + 2 * mid)
        if chunk is None:
            return None
        z = np.lib.stride_tricks.sliding_window_view(chunk, taps)[:n] @ eq
        chunks.append(z)
        gains.append(np.vdot(PILOTS, z[:PILOT]) / PILOT)
        pos += span
    ph = np.unwrap(np.angle(gains))
    amp = np.abs(gains)
    out, nv = [], []
    for b in range(nblk):
        frac = (np.arange(BLOCK) + PILOT / 2) / (PILOT + BLOCK)
        theta = ph[b] + (ph[b + 1] - ph[b]) * frac
        a = np.maximum(amp[b] + (amp[b + 1] - amp[b]) * frac, 1e-9)
        out.append(chunks[b][PILOT:] * np.exp(-1j * theta) / a)
        err = np.mean(np.abs(chunks[b][:PILOT] - gains[b] * PILOTS) ** 2) / max(amp[b] ** 2, 1e-12)
        nv.append(np.full(BLOCK, max(err, 1e-3)))
    return np.concatenate(out)[:need], np.concatenate(nv)[:need]


def _ofdm_symbols(rx, at, w, need):
    out, nv, nxt = [], [], at + PRE * SPS
    nxt -= len(D.rrc()) // 2                     # matched-filter position -> waveform position
    for _ in range(-(-need // BURST)):
        lo = max(0, nxt - 80)
        seg = rx[lo:nxt + OFDM_LEN + 80]
        got = ofdm.demodulate(seg * np.exp(-1j * w * np.arange(lo, lo + len(seg))), BURST, expected=nxt - lo)
        if got is None:
            return None
        out.append(got[0])
        nv.append(got[1])
        found = lo + got[3] - (ofdm.CP + ofdm.N) - ofdm.CP + 4      # burst start from training position
        nxt = found + OFDM_LEN if abs(found - nxt) < 64 else nxt + OFDM_LEN
    return np.concatenate(out)[:need], np.concatenate(nv)[:need]


def _decode(blocks, mod, nbytes, coded):
    """blocks: list of (symbols, noise_var) -> list of parse_packet results."""
    if not blocks:
        return []
    if coded:
        soft = np.stack([fec.llr(s, mod, v) for s, v in blocks])
        perm = fec.permutation(soft.shape[1])
        de = np.zeros_like(soft)
        de[:, perm] = soft
        bits = fec.viterbi_batch(de[:, :2 * ((nbytes + 4) * 8 + fec.K - 1)])
        raws = []
        for row in np.packbits(bits, axis=1):
            raw = row.tobytes()
            body, crc = raw[:nbytes], raw[nbytes:nbytes + 4]
            raws.append(body if zlib.crc32(body).to_bytes(4, "big") == crc else None)
    else:
        raws = [np.packbits(P.demap_bits(s, mod))[:nbytes].tobytes() for s, _ in blocks]
    out = []
    for r in raws:
        got = P.extract_packet(_whiten(r), nbytes) if r is not None else None
        out.append(None if got is None else {"ok": True, "ident": got[0], "payload": got[1]})
    return out


def decode_capture(rx, max_copies=4):
    """Same result shape as asdr_mm_modem.decode_capture."""
    wave, coded = profile()
    rx = np.asarray(rx, np.complex64)
    y = _xcorr(np.concatenate([rx, np.zeros(len(D.rrc()) - 1)]), D.rrc().astype(np.complex64)) / 2
    lag = len(D.rrc()) // 2
    y = np.concatenate([np.zeros(lag, np.complex64), y])[:len(rx)]      # aligned with rx
    hlen = _nsym(P.PACKET_BYTES, "BPSK", coded)
    cycles, got, have_header, tried = [], {}, None, 0
    for at in _find(y):
        if tried >= max_copies:
            break
        w = _cfo(y, at)

        def symbols(need):
            return _sc_symbols(y, at, w, need) if wave == "sc" else _ofdm_symbols(rx, at, w, need)

        first = symbols(2 * hlen)
        if first is None:
            continue
        info = None
        for k in (0, 1):
            res = _decode([(first[0][k * hlen:(k + 1) * hlen], first[1][k * hlen:(k + 1) * hlen])],
                          "BPSK", P.PACKET_BYTES, coded)[0]
            if res and res.get("ok") and res["ident"] == P.META_ID:
                info = P.validate_info(P.unpack_blob(res["payload"]))
            if info:
                break
        if info is None:
            continue
        items = _items(info)
        lengths = [_nsym(nb, mod, coded) for _r, mod, nb, _s, _p in items]
        all_sym = symbols(2 * hlen + sum(lengths))
        if all_sym is None:
            continue
        tried += 1
        if have_header != (info["sess"], info["tx_seq"]):
            have_header, got = (info["sess"], info["tx_seq"]), {}
        offs = np.cumsum([2 * hlen] + lengths)
        cyc = {"info": info, "cfo": float(w * P.RATE / (2 * np.pi)), "base": int(at), "sound": D._new_sound(),
               "packets": {}, "data_slots": 0, "data_ok": 0}
        sig = np.mean(all_sym[1])
        cyc["snr_db"] = float(-10 * np.log10(max(sig, 1e-4)))
        groups = {}
        data_index = 0
        first_copy = not got
        for n, (role, mod, nb, _sym, pid) in enumerate(items):
            block = (all_sym[0][offs[n]:offs[n + 1]], all_sym[1][offs[n]:offs[n + 1]])
            if role == "data":
                data_index += 1
                if not first_copy and len(got) >= info["slots"]:
                    continue
            groups.setdefault((role, mod, nb), []).append((block, pid))
        for (role, mod, nb), members in groups.items():
            results = _decode([b for b, _ in members], mod, nb, coded)
            for (block, pid), res in zip(members, results):
                if role == "sound":
                    st = cyc["sound"][mod]
                    known = P.packet_bytes(pid, P.sound_payload(pid))
                    ref = _map(known, mod, coded)
                    s = block[0]
                    st["n"] += 1
                    st["det"] += 1
                    st["bit_err"] += int(np.sum(P.demap_bits(s, mod) != P.demap_bits(ref, mod)))
                    st["bits"] += len(ref) * BPS[mod]
                    ev = float(np.mean(np.abs(s - ref) ** 2))
                    st["evm2"] += ev * len(s)
                    st["nsym"] += len(s)
                    st["evm_known"] += ev
                    st["evm_known_n"] += 1
                    st["ok"] += int(bool(res and res.get("ok") and res["ident"] == pid))
                elif res and res.get("ok"):
                    k = res["ident"]
                    want = P.last_payload_size(info) if k == info["packets"] - 1 else P.MAX_PAYLOAD
                    if 0 <= k < info["packets"] and len(res["payload"]) == want:
                        cyc["packets"][k] = got[k] = res["payload"]
        # packet statistics come from the first copy only; later copies only fill gaps
        if first_copy:
            cyc["data_slots"], cyc["data_ok"] = data_index, len(cyc["packets"])
        cycles.append(cyc)
        if len(got) >= info["slots"]:
            break
    return {"cycles": cycles}
