#!/usr/bin/env python3
"""Recover image from saved matching 64-QAM diagnostic frames; no GNU Radio rerun."""
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parent
DIR = ROOT / 'adaptive_test_results' / 'diagnostic'
PREAMBLE = bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
OFFSET = 18  # measured: TX bit 18 equals RX bit 0

def bits(data):
    return ''.join(f'{byte:08b}' for byte in data)

def main():
    tx_path = DIR / 'matching_tx_frame.bin'
    rx_path = DIR / 'matching_rx_frame.bin'
    if not tx_path.is_file() or not rx_path.is_file():
        raise FileNotFoundError('Matching diagnostic frames not found. Run diagnose_adaptive_image.py first.')
    tx = tx_path.read_bytes()
    rx = rx_path.read_bytes()
    if not tx.startswith(PREAMBLE):
        raise ValueError('Saved TX frame does not contain expected preamble.')
    payload_length = int.from_bytes(tx[len(PREAMBLE):len(PREAMBLE)+8], 'big')
    payload_start = (len(PREAMBLE) + 8) * 8
    payload_end = payload_start + payload_length * 8
    if payload_length <= 0 or payload_end > len(tx)*8:
        raise ValueError('Invalid payload length in saved TX frame.')
    rx_start = payload_start - OFFSET
    rx_end = payload_end - OFFSET
    received_bits = bits(rx)
    if rx_start < 0 or rx_end > len(received_bits):
        raise ValueError('RX is too short to contain complete payload.')
    recovered_bits = received_bits[rx_start:rx_end]
    recovered = bytes(int(recovered_bits[i:i+8], 2) for i in range(0, len(recovered_bits), 8))
    original = tx[payload_start//8:payload_end//8]
    expected = hashlib.sha256(original).hexdigest()
    actual = hashlib.sha256(recovered).hexdigest()
    errors = sum(a != b for a, b in zip(original, recovered))
    print('Modulation: 64-QAM; noise voltage: 0.0')
    print('Alignment: 18 bits (measured in diagnostic)')
    print('Original image bytes:', len(original))
    print('Recovered image bytes:', len(recovered))
    print('Differing payload bytes:', errors)
    print('Original SHA-256 :', expected)
    print('Recovered SHA-256:', actual)
    if expected != actual:
        print('FAIL: Full image differs. No recovered file written.')
        sys.exit(1)
    out = DIR / 'recovered_diagnostic_image.bin'
    out.write_bytes(recovered)
    print('SUCCESS: EXACT IMAGE RECOVERY')
    print('Recovered image data:', out)
    print('Note: output has .bin extension because original image extension is not recorded in the diagnostic frame.')

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
