#!/usr/bin/env python3
"""Prepare a NEW image for the existing ASDR B210 Format-A BPSK transmitter.

Uses the already verified 10,000-symbol PRBS15 BPSK pilot and Format-A packet
layout.  Makes NEW stream and manifest names, leaving the previously successful
image, its manifest, symbol stream and receiver packet cache untouched.

Run this file from your existing 'mine project' folder with radioconda Python.
A Windows file-picker opens so you can select a JPG, PNG, BMP or WebP image.
The script creates a unique stream + manifest + matching pulse-shaped reference,
then a ZIP to copy to Laptop 2. It never transmits RF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import subprocess
import zipfile
import tempfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PILOT_SYMBOLS = 10_000
PILOT_SEED = 0x7FFF
PREAMBLE = bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
GUARD = bytes([0xA5]) * 32
MAX_PAYLOAD = 1024
HEADER_LENGTH = 10
FULL_PACKET_BYTES = 32 + len(PREAMBLE) + HEADER_LENGTH + MAX_PAYLOAD + 32
SPS = 4
RATE = 1_000_000
ALPHA = 0.35
RRC_SPAN = 11
EXPECTED_PILOT_BITS_SHA = '9a1fdeb41d8cb6b4a5be87bac83dae888cd8ca87a3ef3f48caba7ce831209e71'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pilot_bits() -> np.ndarray:
    state = PILOT_SEED
    bits = np.empty(PILOT_SYMBOLS, dtype=np.uint8)
    for i in range(PILOT_SYMBOLS):
        fb = ((state >> 14) ^ (state >> 13)) & 1
        bits[i] = fb
        state = ((state << 1) | fb) & 0x7FFF
    if hashlib.sha256(bits.tobytes()).hexdigest() != EXPECTED_PILOT_BITS_SHA:
        raise RuntimeError('Pilot checksum failed; refusing to create incompatible stream')
    return bits


def symbol_bytes(bits: np.ndarray, pilot: bool = False) -> bytes:
    """Match the original transmitter precisely: pilot is real +/-1;
    data uses exp(j*pi*bit), including the tiny imaginary rounding at -1.
    """
    if pilot:
        symbols = (1.0 - 2.0 * bits.astype(np.float32)).astype('<c8')
    else:
        symbols = np.exp(1j * np.pi * bits).astype('<c8')
    return symbols.tobytes()


def encode_packet(packet_id: int, payload: bytes) -> bytes:
    return (GUARD + PREAMBLE + packet_id.to_bytes(4, 'big')
            + len(payload).to_bytes(2, 'big')
            + (zlib.crc32(payload) & 0xFFFFFFFF).to_bytes(4, 'big')
            + payload + GUARD)


def prepare(image: Path, root: Path, overwrite: bool = False) -> tuple[Path, Path]:
    image = image.expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f'Image not found: {image}')
    if image.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
        raise ValueError('Use an actual image file: .jpg, .jpeg, .png, .bmp or .webp')
    if image.stat().st_size == 0:
        raise ValueError('Image is empty')
    if image.stat().st_size > 20_000_000:
        raise ValueError('Image too large for this demo; use an image under 20 MB')
    root = root.resolve()
    out_dir = root / 'transmitter'
    if not out_dir.is_dir():
        raise FileNotFoundError(f'Existing transmitter folder not found: {out_dir}')
    template_path = out_dir / 'adaptive_transmission_info.json'
    if not template_path.is_file():
        raise FileNotFoundError(f'Existing validated manifest missing: {template_path}')
    template = json.loads(template_path.read_text(encoding='utf-8-sig'))
    if (template.get('modulation') != 'BPSK'
            or template.get('packet_format', {}).get('id') != 'ASDR-FormatA-v1'
            or template.get('pilot', {}).get('id') != 'ASDR-PILOT-PRBS15-v1'
            or template.get('samples_per_symbol') != SPS):
        raise ValueError('Project template differs from the verified BPSK Format-A protocol')
    if template['packet_format']['full_packet_bytes'] != FULL_PACKET_BYTES:
        raise ValueError('Packet layout differs from verified Format-A')

    image_sha_short = sha256_file(image)[:12]
    stream = out_dir / f'new_{image_sha_short}_symbols.c64'
    manifest_path = out_dir / f'new_{image_sha_short}_manifest.json'
    ref_path = out_dir / f'new_{image_sha_short}_reference.c64'
    if not overwrite:
        existing = [p for p in (stream, manifest_path, ref_path) if p.exists()]
        if existing:
            raise FileExistsError('New-image output already exists: ' + ', '.join(map(str, existing))
                                  + '\nExisting outputs were not changed. Choose another image or pass --overwrite.')

    image_bytes = image.read_bytes()
    image_sha = hashlib.sha256(image_bytes).hexdigest()
    if image_sha == template.get('source_file', {}).get('sha256'):
        raise ValueError('This is the SAME image as the previous successful transmission. Choose a different one.')
    n_packets = (len(image_bytes) + MAX_PAYLOAD - 1) // MAX_PAYLOAD
    packet_payloads = [image_bytes[k:k+MAX_PAYLOAD] for k in range(0, len(image_bytes), MAX_PAYLOAD)]
    assert len(packet_payloads) == n_packets
    bits = pilot_bits()
    symbol_count = PILOT_SYMBOLS
    temp_file = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=out_dir, prefix='.new_bpsk_',
                                         suffix='.tmp', delete=False) as tmp:
            temp_file = Path(tmp.name)
            tmp.write(symbol_bytes(bits, pilot=True))
            for index, payload in enumerate(packet_payloads):
                packet = encode_packet(index, payload)
                packet_bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8), bitorder='big')
                tmp.write(symbol_bytes(packet_bits))
                symbol_count += len(packet_bits)
        stream_hash = sha256_file(temp_file)

        manifest = dict(template)
        manifest['manifest_version'] = 2
        manifest['created_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['rf_transmission_enabled'] = False
        manifest['note'] = 'New image prepared offline; RF requires explicit transmitter --transmit-rf confirmation.'
        manifest['modulation'] = 'BPSK'
        manifest['bits_per_symbol'] = 1
        manifest['mapping'] = 'natural-binary (transmitter_modulation.points_for), MSB first'
        manifest['estimated_snr_db'] = 0.0
        manifest['estimated_noise_power'] = 1.0
        manifest['channel_estimate'] = {
            'provenance': 'SIMULATED_OFFLINE',
            'real_receiver_feedback': False,
            'measurement_time_utc': manifest['created_utc'],
            'feedback_age_s_at_preparation': 0.0,
            'detail': 'FORCED BPSK TEST of a different image; no live channel feedback or AI selection',
        }
        manifest['adaptive_live_channel_estimation'] = False
        manifest['ai'] = {
            'selector': 'TEST_OVERRIDE_NOT_AI',
            'selected_modulation': 'BPSK',
            'note': 'Forced BPSK test for independent RF image recovery',
        }
        manifest['samples_per_symbol'] = SPS
        manifest['sample_rate_hz'] = RATE
        manifest['symbol_rate_hz'] = RATE // SPS
        manifest['rrc'] = {'alpha': ALPHA, 'span_symbols': RRC_SPAN,
                           'ntaps': RRC_SPAN*SPS + 1}
        manifest['center_freq_hz_default'] = 2.45e9
        manifest['stream_file'] = stream.name
        manifest['stream_file_note'] = "relative to this manifest's folder"
        manifest['stream_format'] = 'complex64 little-endian, 1 sample = 1 symbol, pre-pulse-shaping'
        manifest['stream_symbols'] = symbol_count
        manifest['stream_bytes'] = symbol_count * 8
        manifest['stream_sha256'] = stream_hash
        manifest['expected_pulse_shaped_samples'] = symbol_count * SPS
        manifest['pilot'] = {
            'id': 'ASDR-PILOT-PRBS15-v1', 'modulation': 'BPSK',
            'sequence': 'PRBS15', 'polynomial': 'x^15 + x^14 + 1',
            'seed_hex': '0x7fff',
            'mapping': 'bit 0 -> +1+0j, bit 1 -> -1+0j',
            'symbols': PILOT_SYMBOLS, 'start_symbol': 0,
            'end_symbol_exclusive': PILOT_SYMBOLS,
            'start_sample_after_interpolation': 0,
            'end_sample_exclusive_after_interpolation': PILOT_SYMBOLS * SPS,
            'amplitude': 1.0, 'bits_sha256': EXPECTED_PILOT_BITS_SHA,
        }
        manifest['data'] = {
            'start_symbol': PILOT_SYMBOLS,
            'start_sample_after_interpolation': PILOT_SYMBOLS * SPS,
            'symbols': symbol_count - PILOT_SYMBOLS,
            'padding': 'zero bits appended to the end of EACH packet to a multiple of bits_per_symbol (matters for 8PSK, 64QAM)',
        }
        last_packet_bytes = 32+16+HEADER_LENGTH+len(packet_payloads[-1])+32
        manifest['packet_format'] = {
            'id': 'ASDR-FormatA-v1',
            'layout': '32xA5 | preamble16 | id4 len2 crc32(payload)4 (big-endian) | payload<=1024 | 32xA5',
            'preamble_hex': PREAMBLE.hex().upper(),
            'packets': n_packets,
            'full_packet_bytes': FULL_PACKET_BYTES,
            'full_packet_symbols': FULL_PACKET_BYTES * 8,
            'last_packet_bytes': last_packet_bytes,
            'last_packet_symbols': last_packet_bytes * 8,
            'padding_bits_full_packet': 0,
            'padding_bits_last_packet': 0,
            'packet_k_start_symbol': '10000 + k*full_packet_symbols',
        }
        manifest['source_file'] = {'name': image.name, 'bytes': len(image_bytes),
                                   'sha256': hashlib.sha256(image_bytes).hexdigest()}
        manifest['sha256_and_packet_count_are_in_band'] = False
        manifest['sha256_note'] = 'File SHA-256 and packet count are NOT in-band; the receiver needs this manifest.'
        manifest['packets'] = n_packets
        manifest['symbols'] = symbol_count
        manifest['stream_file_abs'] = str(stream)
        manifest_text = json.dumps(manifest, indent=2) + '\n'
        # Check that we never accidentally altered or truncated the generated symbols.
        if temp_file.stat().st_size != manifest['stream_bytes']:
            raise RuntimeError('Stream size verification failed')
        os.replace(temp_file, stream)
        temp_file = None
        manifest_path.write_text(manifest_text, encoding='utf-8')
        print('NEW IMAGE PREPARED (no RF transmitted)')
        print(f'Original image : {image.name}')
        print(f'Image bytes    : {len(image_bytes):,}')
        print(f'SHA-256        : {manifest["source_file"]["sha256"]}')
        print(f'Packet count   : {n_packets}')
        print(f'Symbols        : {symbol_count:,}')
        print(f'Waveform time  : {symbol_count*SPS/RATE:.3f} s at 1 MS/s')
        print(f'Stream         : {stream}')
        print(f'Manifest       : {manifest_path}')
        print(f'Next dry-run   : python adaptive_sdr_transmitter_live.py --manifest "{manifest_path}" --dry-run --shaped-out "{ref_path}"')
        print('IMPORTANT: Copy the NEW manifest and NEW reference to Laptop 2. Use a NEW empty packet cache.')
        return stream, manifest_path, ref_path
    finally:
        if temp_file is not None:
            temp_file.unlink(missing_ok=True)


def choose_image() -> Path:
    """Pick an image by clicking it, with a console fallback."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        app = tk.Tk()
        app.withdraw()
        app.attributes('-topmost', True)
        try:
            selected = filedialog.askopenfilename(
                parent=app, title='Choose the image to transmit over B210',
                filetypes=[('Image files', '*.jpg *.jpeg *.png *.bmp *.webp'),
                           ('All files', '*.*')])
        finally:
            app.destroy()
        if selected:
            return Path(selected)
        raise RuntimeError('No image selected; nothing changed')
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        # A few radioconda builds omit Tk. Use Windows' own picker instead.
        if sys.platform == 'win32':
            ps_script = (
                'Add-Type -AssemblyName System.Windows.Forms; '
                '$d = New-Object System.Windows.Forms.OpenFileDialog; '
                '$d.Title = "Choose the image to transmit over B210"; '
                '$d.Filter = "Images|*.jpg;*.jpeg;*.png;*.bmp;*.webp"; '
                'if ($d.ShowDialog() -eq "OK") { $d.FileName }'
            )
            r = subprocess.run(['powershell.exe', '-NoProfile', '-Command', ps_script],
                               capture_output=True, text=True)
            selected = r.stdout.strip()
            if r.returncode == 0 and selected:
                return Path(selected)
        typed = input('Enter the full path to your image (or Enter to cancel): ').strip().strip('"')
        if typed:
            return Path(typed)
        raise RuntimeError('No image selected; nothing changed')


def make_transfer_zip(manifest: Path, reference: Path) -> Path:
    short_hash = manifest.name.split('_')[1]
    archive = manifest.parent.parent / f'new_image_{short_hash}_to_laptop2.zip'
    with zipfile.ZipFile(archive, 'w', allowZip64=True, compression=zipfile.ZIP_STORED) as z:
        z.write(manifest, arcname=manifest.name)
        z.write(reference, arcname=reference.name)
    return archive


def main() -> int:
    ap = argparse.ArgumentParser(description='Choose a NEW image with a file picker, prepare BPSK and make RX ZIP')
    ap.add_argument('--image', type=Path, help='Optional image path; omit to choose in file picker')
    ap.add_argument('--project', type=Path, default=Path.cwd(), help='Existing mine project root')
    ap.add_argument('--overwrite', action='store_true', help='Rebuild files for this particular image hash')
    ap.add_argument('--skip-dry-run', action='store_true', help='Only prepare manifest and symbol stream (offline testing)')
    a = ap.parse_args()
    try:
        image = a.image if a.image is not None else choose_image()
        print(f'Chosen image: {image}', flush=True)
        stream, manifest, reference = prepare(image, a.project, a.overwrite)
        if a.skip_dry_run:
            print('Dry-run skipped; no reference or ZIP created.')
            return 0
        tx = a.project.resolve() / 'b210_transmitter_package' / 'b210_transmitter_package' / 'adaptive_sdr_transmitter_live.py'
        if not tx.is_file():
            raise FileNotFoundError(f'Existing live transmitter missing: {tx}')
        command = [sys.executable, str(tx), '--manifest', str(manifest),
                   '--dry-run', '--shaped-out', str(reference)]
        print('\nVerifying and pulse-shaping new BPSK waveform (NO RF)...', flush=True)
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            raise RuntimeError('Transmitter dry-run failed. No transfer ZIP created; check GNU Radio environment.')
        if not reference.is_file() or reference.stat().st_size != json.loads(manifest.read_text())['expected_pulse_shaped_samples'] * 8:
            raise RuntimeError('Reference waveform size check failed; no ZIP created.')
        archive = make_transfer_zip(manifest, reference)
        print('\n============================================')
        print('SUCCESS: NEW IMAGE READY. NO RF TRANSMITTED.')
        print(f'Chosen file       : {image}')
        print(f'New manifest      : {manifest}')
        print(f'Receiver ZIP      : {archive}')
        print('Copy the ZIP to Laptop 2 and extract it in sdr mini5thsem.')
        print('Use a fresh receiver packet cache for this NEW image.')
        print('\nLAPTOP 1 TX COMMAND:')
        print(f'& "{sys.executable}" "{tx}" --manifest "{manifest}" --transmit-rf --serial 36C3FB3 --gain 50 --duration 180')
        print('Only run RF with your verified current TX serial, antenna and authorized test setup.')
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'PREPARATION FAILED: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
