#!/usr/bin/env python3
"""ASDR B210 BPSK over-the-air video protocol v1.

Both computers install this SAME fixed protocol file ONCE. No per-video
reference, manifest, hash or payload needs to be copied to the receiver.

On-air frame: PRBS15(10,000 symbols) + four identical full-length metadata
Format-A packets (ID FFFFFFFF) + numbered Format-A video packets.
Format-A packet: 32*A5 | 16-byte preamble | ID(4) | length(2) | CRC32(4) |
payload(1..1024) | 32*A5. MSB-first BPSK: 0 -> +1, 1 -> -1.

This module never transmits RF and is hardware-independent.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
import zlib
from pathlib import Path
import numpy as np

PILOT_SYMBOLS = 10000
PILOT_SEED = 0x7FFF
PREAMBLE = bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
GUARD = b'\xA5' * 32
MAX_PAYLOAD = 1024
OVERHEAD = 32 + 16 + 10 + 32
PACKET_BYTES = OVERHEAD + MAX_PAYLOAD
PACKET_SYMBOLS = PACKET_BYTES * 8
METADATA_ID = 0xFFFFFFFF
METADATA_REPEATS = 4
MAGIC = 'ASDR-AIR-VIDEO-V1'
SPS = 4
RATE = 1_000_000
RRC_ALPHA = .35
RRC_TAPS = 45
MAX_VIDEO_BYTES = 1_500_000
# Padding after the final packet protects the last CRC guard from
# truncation of the pulse-shaped TX filter at a repeated-frame boundary.
FRAME_PAD_SYMBOLS = 128
PILOT_SHA = '9a1fdeb41d8cb6b4a5be87bac83dae888cd8ca87a3ef3f48caba7ce831209e71'


def pilot_bits():
    state = PILOT_SEED
    bits = np.empty(PILOT_SYMBOLS, np.uint8)
    for i in range(PILOT_SYMBOLS):
        fb = ((state >> 14) ^ (state >> 13)) & 1
        bits[i] = fb
        state = ((state << 1) | fb) & 0x7FFF
    if hashlib.sha256(bits.tobytes()).hexdigest() != PILOT_SHA:
        raise RuntimeError('Pilot checksum mismatch; protocol implementation corrupt.')
    return bits


def pilot_symbols():
    return (1 - 2 * pilot_bits().astype(np.float32)).astype(np.complex64)


def bpsk_symbols(data: bytes):
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder='big')
    # Preserve the original Format-A transmitter's np.exp(1j*pi*bits) mapping.
    return np.exp(1j*np.pi*bits).astype(np.complex64)


def packet_bytes(packet_id: int, payload: bytes) -> bytes:
    if not (0 <= packet_id <= 0xFFFFFFFF and 0 < len(payload) <= MAX_PAYLOAD):
        raise ValueError('Invalid Format-A packet id/payload length')
    return (GUARD + PREAMBLE + packet_id.to_bytes(4, 'big') +
            len(payload).to_bytes(2, 'big') +
            (zlib.crc32(payload) & 0xFFFFFFFF).to_bytes(4, 'big') + payload + GUARD)


def extract_packet(data: bytes, expected_id: int | None = None):
    if len(data) < OVERHEAD or data[:32] != GUARD or data[32:48] != PREAMBLE or data[-32:] != GUARD:
        return None
    ident = int.from_bytes(data[48:52], 'big')
    length = int.from_bytes(data[52:54], 'big')
    crc = int.from_bytes(data[54:58], 'big')
    if length < 1 or length > MAX_PAYLOAD or len(data) != OVERHEAD+length:
        return None
    if expected_id is not None and ident != expected_id:
        return None
    payload = data[58:58+length]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        return None
    return ident, payload


def create_metadata(video_name: str, video_data: bytes):
    if not (1 <= len(video_data) <= MAX_VIDEO_BYTES):
        raise ValueError(f'Video file must be 1..{MAX_VIDEO_BYTES:,} bytes for this BPSK demo. Choose a short compressed clip under 1.5 MB.')
    # Accept supported video extensions; bytes transmitted unchanged.
    suffix = Path(video_name).suffix.lower()
    if suffix not in ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'):
        raise ValueError('Choose an MP4/MOV/AVI/MKV/WEBM/M4V video')
    filename = Path(video_name).name
    filename = filename.encode('utf-8', 'ignore')[:140].decode('utf-8', 'ignore')
    n = math.ceil(len(video_data)/MAX_PAYLOAD)
    info = {'magic': MAGIC, 'version': 1, 'name': filename, 'size': len(video_data),
            'sha256': hashlib.sha256(video_data).hexdigest(), 'packets': n,
            'chunk_bytes': MAX_PAYLOAD, 'metadata_repeats': METADATA_REPEATS}
    blob = json.dumps(info, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode('ascii')
    if len(blob)+2 > MAX_PAYLOAD:
        raise ValueError('Metadata too long')
    # Fixed 1024 bytes; CRC covers the entire metadata (including padding).
    return len(blob).to_bytes(2, 'big') + blob + bytes(MAX_PAYLOAD-2-len(blob)), info


def validate_metadata(payload: bytes):
    if len(payload) != MAX_PAYLOAD:
        return None
    length = int.from_bytes(payload[:2], 'big')
    if not (10 < length <= 900) or any(payload[2+length:]):
        return None
    try:
        info = json.loads(payload[2:2+length].decode('ascii'))
        if info.get('magic') != MAGIC or info.get('version') != 1:
            return None
        size = info['size']; packets = info['packets']; sha = info['sha256']
        if type(size) is not int or not (1 <= size <= MAX_VIDEO_BYTES):
            return None
        if type(packets) is not int or packets != math.ceil(size / MAX_PAYLOAD):
            return None
        if info.get('chunk_bytes') != MAX_PAYLOAD or info.get('metadata_repeats') != METADATA_REPEATS:
            return None
        if not isinstance(sha, str) or not re.fullmatch('[a-f0-9]{64}', sha):
            return None
        name = info.get('name')
        if not isinstance(name, str) or not (1 <= len(name) <= 140):
            return None
        if Path(name).name != name or name in ('.', '..') or '\\' in name or '/' in name:
            return None
        if Path(name).suffix.lower() not in ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'):
            return None
        return info
    except (ValueError, UnicodeError, KeyError, TypeError):
        return None


def frame_symbols(info):
    n = info['packets']; size = info['size']
    last_len = size - (n-1)*MAX_PAYLOAD
    return (PILOT_SYMBOLS + METADATA_REPEATS*PACKET_SYMBOLS +
            (n-1)*PACKET_SYMBOLS + (OVERHEAD+last_len)*8 + FRAME_PAD_SYMBOLS)


def last_payload_size(info):
    return info['size'] - (info['packets']-1)*MAX_PAYLOAD


def iter_frame_packets(info, video_bytes):
    metadata, expected = create_metadata(info['name'], video_bytes)
    if expected['sha256'] != info['sha256']:
        raise ValueError('Input metadata does not match video bytes')
    for _ in range(METADATA_REPEATS):
        yield packet_bytes(METADATA_ID, metadata)
    for i in range(info['packets']):
        yield packet_bytes(i, video_bytes[i*MAX_PAYLOAD:(i+1)*MAX_PAYLOAD])


def rrc_taps():
    """Unit-energy raised-cosine-root filter; shape matches GNU Radio firdes."""
    x = (np.arange(RRC_TAPS, dtype=np.float64)-(RRC_TAPS-1)/2)/SPS
    b = RRC_ALPHA
    taps = np.empty_like(x)
    for i,t in enumerate(x):
        if abs(t) < 1e-12:
            taps[i] = 1+b*(4/np.pi-1)
        elif abs(abs(t)-1/(4*b)) < 1e-10:
            taps[i] = b/np.sqrt(2)*((1+2/np.pi)*np.sin(np.pi/(4*b)) + (1-2/np.pi)*np.cos(np.pi/(4*b)))
        else:
            taps[i] = (np.sin(np.pi*t*(1-b))+4*b*t*np.cos(np.pi*t*(1+b)))/(np.pi*t*(1-(4*b*t)**2))
    return (taps/np.sqrt(np.sum(taps*taps))).astype(np.float32)


def local_pilot_waveform():
    """Generate only shared pilot for RF correlation, never video-dependent samples."""
    up = np.zeros(PILOT_SYMBOLS*SPS, dtype=np.complex64)
    up[::SPS] = pilot_symbols()
    return np.convolve(up, rrc_taps(), mode='full')[:len(up)].astype(np.complex64)
