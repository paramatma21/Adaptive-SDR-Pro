"""Repeated SIMULATED trials -> CSV.  python -m ext.bench [trials]"""
import csv, sys, time
import numpy as np
from . import fec, ofdm
import asdr_mm_protocol as P

RNG = np.random.default_rng(7)


def noise(shape, var):
    return np.sqrt(var / 2) * (RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape))


def trial(mod, snr_db, coded, use_ofdm=False, size=256):
    data, var = RNG.bytes(size), 10 ** (-snr_db / 10)
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    tx = fec.protect(data, mod) if coded else P.map_bits(bits, mod)
    if use_ofdm:
        wave = np.concatenate([np.zeros(137), ofdm.modulate(tx), np.zeros(200)])
        wave = np.convolve(wave, [1, 0, 0.25j, 0.12])[:len(wave)]          # multipath
        wave *= np.exp(2j * np.pi * 0.001 * np.arange(len(wave)))          # CFO
        got = ofdm.demodulate(wave + noise(len(wave), var), len(tx))
        if got is None:
            return False, None, len(tx)
        rx, nv = got[0], got[1]
    else:
        rx, nv = tx + noise(len(tx), var), var
    evm = float(np.mean(np.abs(rx - tx) ** 2))
    if coded:
        ok = fec.recover(rx, size, mod, nv) == data
    else:
        ok = np.packbits(P.demap_bits(rx, mod))[:size].tobytes() == data
    return ok, evm, len(tx)


def run(trials=40, path="ext_results.csv"):
    rows = []
    for wave, mods_snr in (("single", {"BPSK": 6, "QPSK": 9, "16QAM": 16}), ("ofdm", {"BPSK": 12, "QPSK": 15, "16QAM": 22})):
        for mod, snr in mods_snr.items():
            for coded in (False, True):
                t0, res = time.time(), []
                for _ in range(trials):
                    res.append(trial(mod, snr, coded, wave == "ofdm"))
                per = 1 - np.mean([r[0] for r in res])
                evm = [r[1] for r in res if r[1] is not None]
                rows.append(dict(waveform=wave, mod=mod, snr_db=snr, fec=coded, trials=trials, per=round(float(per), 3),
                                 evm_snr_db=round(float(-10 * np.log10(np.mean(evm))), 1) if evm else None,
                                 goodput_bits_per_symbol=round(float((1 - per) * 2048 / res[0][2]), 3),
                                 cpu_ms=round(1000 * (time.time() - t0) / trials, 1)))
                print(rows[-1], flush=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
