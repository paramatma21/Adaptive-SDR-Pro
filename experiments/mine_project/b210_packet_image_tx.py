#!/usr/bin/env python3
"""Packetized BPSK image transmitter for Laptop 1 / USRP B210.

Reads the EXISTING adaptive_selected_symbols.c64; creates its own packet
symbol file, then streams it continuously. Does not alter the original file.
"""
from pathlib import Path
import math
import signal
import struct
import sys
import zlib

import numpy as np
from gnuradio import blocks, filter, gr, uhd
from gnuradio.filter import firdes

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "adaptive_selected_symbols.c64"
PACKETS = ROOT / "packet_tx_symbols.c64"
SERIAL = "36C3FB3"
SAMPLE_RATE = 1_000_000
SPS = 8
CENTER_FREQ = 2.45e9
TX_GAIN = 10
PAYLOAD_BYTES = 128
SYNC = np.random.default_rng(20261216).integers(0, 256, size=24, dtype=np.uint8).tobytes()
IMAGE_PREAMBLE = bytes.fromhex("D391C57A2E6B84F04DA732E956B1C80F")


def prepare_packets():
    if not SOURCE.is_file():
        sys.exit(f"Missing existing symbol file: {SOURCE}")
    symbols = np.memmap(SOURCE, dtype=np.complex64, mode="r")
    if len(symbols) % 8:
        sys.exit("The BPSK source file does not contain a whole number of bytes.")
    bits = (symbols.real > 0).astype(np.uint8)
    frame = np.packbits(bits).tobytes()
    if not frame.startswith(IMAGE_PREAMBLE):
        if bytes(x ^ 0xFF for x in frame[:16]) == IMAGE_PREAMBLE:
            frame = bytes(x ^ 0xFF for x in frame)
        else:
            sys.exit("Source BPSK symbols do not begin with the expected image preamble. No RF started.")
    if len(frame) < len(IMAGE_PREAMBLE) + 64:
        sys.exit("Source image frame is too short.")

    count = math.ceil(len(frame) / PAYLOAD_BYTES)
    if count > 65535:
        sys.exit("Input is too large for the packet sequence numbers.")
    packet_size = len(SYNC) + 8 + PAYLOAD_BYTES + 4
    out = np.memmap(PACKETS, dtype=np.complex64, mode="w+", shape=(count * packet_size * 8,))
    offset = 0
    for seq in range(count):
        data = frame[seq * PAYLOAD_BYTES: (seq + 1) * PAYLOAD_BYTES]
        hdr = struct.pack("<HHHH", seq, count, len(data), 0)
        padded = data.ljust(PAYLOAD_BYTES, b"\x00")
        body = hdr + padded
        crc = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
        b = np.unpackbits(np.frombuffer(SYNC + body + crc, dtype=np.uint8))
        mod = (2.0 * b.astype(np.float32) - 1.0).astype(np.complex64)
        out[offset:offset + len(mod)] = mod
        offset += len(mod)
    out.flush()
    del out
    print(f"Original frame: {len(frame):,} bytes")
    print(f"Packet count: {count}; 128 payload bytes per packet")
    print(f"One full repeat takes about {offset * SPS / SAMPLE_RATE:.1f} seconds")
    print(f"Generated: {PACKETS} ({PACKETS.stat().st_size:,} bytes)")


class PacketTransmitter(gr.top_block):
    def __init__(self):
        super().__init__("B210 Packetized Image BPSK TX")
        taps = firdes.root_raised_cosine(1.0, SPS, 1.0, 0.35, 11 * SPS + 1)
        # Raise useful baseband amplitude while retaining substantial headroom.
        taps = [1.5 * t for t in taps]
        self.source = blocks.file_source(gr.sizeof_gr_complex, str(PACKETS), True)
        self.pulse = filter.interp_fir_filter_ccf(SPS, taps)
        self.radio = uhd.usrp_sink(
            f"serial={SERIAL}", uhd.stream_args(cpu_format="fc32", channels=[0]), ""
        )
        self.radio.set_samp_rate(SAMPLE_RATE)
        self.radio.set_center_freq(CENTER_FREQ, 0)
        self.radio.set_antenna("TX/RX", 0)
        self.radio.set_gain(TX_GAIN, 0)
        self.connect(self.source, self.pulse, self.radio)


def main():
    import os as _os, sys as _sys
    if _os.environ.get("ASDR_ALLOW_LEGACY") != "1":
        _sys.exit("LEGACY SCRIPT DISABLED: this uses a different packet format / hard-coded "
                  "serial and gain than the final Laptop 1 flow. Use transmitter\\transmitter_packet.py, "
                  "adaptive_sdr_transmitter.py and adaptive_sdr_transmitter_live.py instead. "
                  "(Set ASDR_ALLOW_LEGACY=1 only if you really intend to run this old script.)")
    prepare_packets()
    tb = PacketTransmitter()
    print("Packetized BPSK transmitting at 2.45 GHz, 1 MSps, TX gain 10 dB.")
    print("Press Enter to stop; use only in an authorized lab setup.")
    tb.start()
    try:
        input()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        tb.stop()
        tb.wait()
    print("Transmitter stopped.")


if __name__ == "__main__":
    main()
