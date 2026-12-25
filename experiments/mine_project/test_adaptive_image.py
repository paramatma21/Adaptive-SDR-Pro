#!/usr/bin/env python3
"""Zero-noise, 64-QAM GNU Radio image round-trip test (no SDR hardware)."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
GRAPH = ROOT / 'gnuradio' / 'adaptive_multimedia_transfer.py'
TX = ROOT / 'tx_frame.bin'
RX = ROOT / 'rx_adaptive_frame.bin'
PREAMBLE = bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
GUARD = bytes([0xA5]) * 256


def bits_of(data):
    return ''.join(f'{b:08b}' for b in data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Path to a small PNG or JPG image')
    args = parser.parse_args()
    source = args.image.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
        parser.error('Provide an existing image file (.png, .jpg, .jpeg, .bmp, .webp).')
    if not GRAPH.is_file():
        parser.error(f'GNU Radio generated flowgraph not found: {GRAPH}')
    if source.stat().st_size > 2_000_000:
        parser.error('First test requires an image smaller than 2 MB.')
    payload = source.read_bytes()
    frame = PREAMBLE + len(payload).to_bytes(8, 'big') + payload + GUARD
    backup = None
    if TX.exists():
        backup = tempfile.NamedTemporaryFile(prefix='original_tx_', suffix='.bin', delete=False)
        backup.close()
        shutil.copy2(TX, backup.name)
    try:
        TX.write_bytes(frame)
        # Load the already generated graph; it starts at 64-QAM and zero noise.
        spec = importlib.util.spec_from_file_location('adaptive_multimedia_transfer', GRAPH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tb = module.adaptive_multimedia_transfer()
        if tb.get_bits_per_symbol() != 6:
            raise RuntimeError('Expected generated graph to initialize at 64-QAM (6 bits/symbol).')
        tb.set_noise_voltage(0.0)
        print('GNU Radio simulation: 64-QAM, noise voltage 0.0')
        print(f'Original image: {source}')
        print(f'Original size: {len(payload)} bytes')
        tb.run()
        # Close file sinks before reading their outputs.
        del tb
        received = RX.read_bytes()
        rx_bits = bits_of(received)
        marker = bits_of(PREAMBLE)
        positions = []
        start = 0
        while True:
            pos = rx_bits.find(marker, start)
            if pos < 0:
                break
            positions.append(pos)
            start = pos + 1
        print(f'Received frame bytes: {len(received)}')
        print(f'Preamble bit positions: {positions[:10]}')
        expected_hash = hashlib.sha256(payload).hexdigest()
        for pos in positions:
            header_start = pos + len(marker)
            header_end = header_start + 64
            if header_end > len(rx_bits):
                continue
            n = int(rx_bits[header_start:header_end], 2)
            if n != len(payload):
                continue
            payload_end = header_end + n * 8
            if payload_end > len(rx_bits):
                continue
            data_bits = rx_bits[header_end:payload_end]
            recovered = bytes(int(data_bits[i:i+8], 2) for i in range(0, len(data_bits), 8))
            actual_hash = hashlib.sha256(recovered).hexdigest()
            if actual_hash == expected_hash:
                outdir = ROOT / 'adaptive_test_results'
                outdir.mkdir(exist_ok=True)
                out = outdir / ('recovered_' + source.name)
                out.write_bytes(recovered)
                print(f'Alignment: {pos} bits')
                print(f'Original SHA-256 : {expected_hash}')
                print(f'Recovered SHA-256: {actual_hash}')
                print(f'Recovered image: {out}')
                print('SUCCESS: EXACT IMAGE RECOVERY')
                return
        print(f'Original SHA-256: {expected_hash}')
        raise RuntimeError('Exact recovery failed: preamble, length, or SHA-256 mismatch.')
    finally:
        if backup is not None:
            shutil.copy2(backup.name, TX)
            Path(backup.name).unlink(missing_ok=True)
        else:
            TX.unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
