#!/usr/bin/env python3
"""Diagnose a zero-noise adaptive GNU Radio image round trip."""
from pathlib import Path
import hashlib
import importlib.util
import shutil
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog

ROOT = Path(__file__).resolve().parent
GRAPH = ROOT / 'gnuradio' / 'adaptive_multimedia_transfer.py'
TX = ROOT / 'tx_frame.bin'
RX = ROOT / 'rx_adaptive_frame.bin'
OUT = ROOT / 'adaptive_test_results' / 'diagnostic'
PREAMBLE = bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
GUARD = b'\xa5' * 256

def bit_string(data):
    return ''.join(format(b, '08b') for b in data)

def main():
    if not GRAPH.is_file():
        raise FileNotFoundError(f'Generated GNU Radio graph missing: {GRAPH}')
    root = tk.Tk()
    root.withdraw()
    selected = filedialog.askopenfilename(title='Select image to diagnose', filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.webp')])
    root.destroy()
    if not selected:
        print('No image selected. No files changed.')
        return
    source = Path(selected)
    if source.stat().st_size > 2_000_000:
        raise ValueError('Select an image smaller than 2 MB for this test.')
    payload = source.read_bytes()
    frame = PREAMBLE + len(payload).to_bytes(8, 'big') + payload + GUARD
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'matching_tx_frame.bin').write_bytes(frame)
    backup_path = None
    if TX.exists():
        with tempfile.NamedTemporaryFile(prefix='original_tx_', suffix='.bin', delete=False) as temp:
            backup_path = Path(temp.name)
        shutil.copy2(TX, backup_path)
    try:
        TX.write_bytes(frame)
        spec = importlib.util.spec_from_file_location('adaptive_multimedia_transfer', GRAPH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tb = module.adaptive_multimedia_transfer()
        if tb.get_bits_per_symbol() != 6:
            raise RuntimeError('Graph must initialize with bits_per_symbol=6 for this test.')
        tb.set_noise_voltage(0.0)
        print('Running 64-QAM with noise voltage 0.0...', flush=True)
        tb.run()
        del tb
        if not RX.is_file():
            raise FileNotFoundError(f'No received frame at {RX}')
        shutil.copy2(RX, OUT / 'matching_rx_frame.bin')
        received = RX.read_bytes()
        print('Original image bytes:', len(payload))
        print('TX frame bytes:', len(frame))
        print('RX frame bytes:', len(received))
        print('TX first 24 bytes:', frame[:24].hex())
        print('RX first 24 bytes:', received[:24].hex())
        print('Original image SHA-256:', hashlib.sha256(payload).hexdigest())
        # Compare the first 8192 transmitted and received bits at various offsets.
        # This distinguishes a simple channel delay from widespread symbol errors.
        tx_bits = bit_string(frame[:1100])
        rx_bits = bit_string(received[:1100])
        comparisons = []
        for offset in range(-96, 97):
            start_tx = max(0, offset)
            start_rx = max(0, -offset)
            n = min(4096, len(tx_bits)-start_tx, len(rx_bits)-start_rx)
            if n < 1024:
                continue
            a = tx_bits[start_tx:start_tx+n]
            b = rx_bits[start_rx:start_rx+n]
            errors = sum(x != y for x, y in zip(a, b))
            comparisons.append((errors / n, offset, errors, n))
        comparisons.sort()
        print('Best bit alignment candidates (BER, TX shift vs RX, errors, bits):')
        for ber, offset, errors, n in comparisons[:5]:
            print(f'  BER={ber:.6f}, offset={offset}, errors={errors}/{n}')
        if comparisons and comparisons[0][0] == 0:
            print('RESULT: Zero-error bit alignment found. Framing recovery can be corrected.')
        else:
            print('RESULT: No zero-error alignment found. Investigate mapping/packing/decoding.')
        print('Matching TX/RX copies saved in:', OUT)
    finally:
        if backup_path is not None:
            shutil.copy2(backup_path, TX)
            backup_path.unlink(missing_ok=True)
        else:
            TX.unlink(missing_ok=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
