"""Shared Laptop 1 stream specification: pilot, RRC parameters, layout constants.

This module is the ONE definition of the acquisition pilot and of the final
IQ-stream layout.  The transmitter builder, the SNR estimator, the pilot
detectors' test harness and the verification script all import it, so they
cannot drift apart.

FINAL SYMBOL-STREAM LAYOUT  (file: transmitter/adaptive_selected_symbols.c64,
complex64 little-endian, 1 sample = 1 symbol, BEFORE pulse shaping)

    [ PILOT : 10000 BPSK symbols ][ PACKET 0 ][ PACKET 1 ] ... [ PACKET N-1 ]

* PILOT   : PRBS15 (x^15 + x^14 + 1, seed 0x7FFF), bit 0 -> +1, bit 1 -> -1,
            real-valued BPSK, unit amplitude, independent of the data
            modulation.  Occupies symbols [0, 10000).
* PACKET i: Format A bytes, unchanged from transmitter_packet.py
            (32x0xA5 | 16-byte preamble | id(4,BE) len(2,BE) crc32(4,BE) |
            payload (<=1024) | 32x0xA5), expanded MSB-first into bits, padded
            with zero bits at the END OF EACH PACKET to a multiple of the
            bits-per-symbol, then mapped with the natural-binary constellation
            (transmitter_modulation.points_for).
            Padding matters only for 8PSK (3 b/sym) and 64QAM (6 b/sym).
* Data begins at symbol index PILOT_SYMBOLS (10000) = sample 40000 after
  4x interpolation.  Pulse shaping (RRC, alpha 0.35, 11 symbols, 4 sps) is
  applied by GNU Radio to the whole stream.
"""
from __future__ import annotations

import hashlib

import numpy as np

# ---------------------------------------------------------------- pilot
PILOT_ID = "ASDR-PILOT-PRBS15-v1"
PILOT_SYMBOLS = 10000
PILOT_MODULATION = "BPSK"
PILOT_POLY = "x^15 + x^14 + 1"
PILOT_SEED = 0x7FFF
PILOT_MAPPING = "bit 0 -> +1+0j, bit 1 -> -1+0j"

# ---------------------------------------------------------------- RF / DSP
SPS = 4
from asdr_rate import sample_rate
SAMPLE_RATE = sample_rate()          # samples/s at the USRP; symbol rate = rate/SPS
SYMBOL_RATE = SAMPLE_RATE // SPS
RRC_ALPHA = 0.35
RRC_SPAN_SYMBOLS = 11
RRC_NTAPS = RRC_SPAN_SYMBOLS * SPS + 1
CENTER_FREQ_HZ = 2.45e9

# ---------------------------------------------------------------- Format A
PACKET_FORMAT_ID = "ASDR-FormatA-v1"
GUARD_BYTE = 0xA5
GUARD_LEN = 32
PREAMBLE = bytes.fromhex("D391C57A2E6B84F04DA732E956B1C80F")
HEADER_LEN = 10                   # id(4) + length(2) + crc32(4)
MAX_PAYLOAD = 1024


def pilot_bits(n: int = PILOT_SYMBOLS) -> np.ndarray:
    """First n bits of PRBS15 (x^15+x^14+1), seed 0x7FFF. Pure integer logic."""
    if not 0 < n <= 32767:
        raise ValueError("pilot length must be 1..32767 (PRBS15 period)")
    state = PILOT_SEED
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        fb = ((state >> 14) ^ (state >> 13)) & 1
        out[i] = fb
        state = ((state << 1) | fb) & 0x7FFF
    return out


def pilot_symbols(n: int = PILOT_SYMBOLS) -> np.ndarray:
    """Pilot as complex64 BPSK symbols (+1 / -1)."""
    bits = pilot_bits(n)
    return (1.0 - 2.0 * bits.astype(np.float32)).astype(np.complex64)


def pilot_bits_sha256() -> str:
    return hashlib.sha256(pilot_bits().tobytes()).hexdigest()


def pilot_description() -> dict:
    """Metadata block describing the pilot (written into the manifest)."""
    return {
        "id": PILOT_ID,
        "modulation": PILOT_MODULATION,
        "sequence": "PRBS15",
        "polynomial": PILOT_POLY,
        "seed_hex": hex(PILOT_SEED),
        "mapping": PILOT_MAPPING,
        "symbols": PILOT_SYMBOLS,
        "start_symbol": 0,
        "end_symbol_exclusive": PILOT_SYMBOLS,
        "start_sample_after_interpolation": 0,
        "end_sample_exclusive_after_interpolation": PILOT_SYMBOLS * SPS,
        "amplitude": 1.0,
        "bits_sha256": pilot_bits_sha256(),
    }


def rrc_taps():
    """RRC taps exactly as used by every GNU Radio flowgraph in the project."""
    from gnuradio.filter import firdes  # imported lazily: needs GNU Radio
    return firdes.root_raised_cosine(1.0, SPS, 1.0, RRC_ALPHA, RRC_NTAPS)


if __name__ == "__main__":
    b = pilot_bits(32)
    print("Pilot id      :", PILOT_ID)
    print("First 32 bits :", "".join(map(str, b)))
    print("Bits SHA-256  :", pilot_bits_sha256())
    s = pilot_symbols()
    print("Symbols       :", len(s), " mean power:", float(np.mean(np.abs(s) ** 2)))
