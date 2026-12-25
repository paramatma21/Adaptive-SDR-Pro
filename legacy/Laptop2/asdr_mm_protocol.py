#!/usr/bin/env python3
"""ASDR multimedia protocol v3 (BPSK + QPSK + 16-QAM + 64-QAM), hardware independent.

Reuses the working BPSK design unchanged:
  * same 10,000-symbol PRBS15 BPSK pilot (pilot_spec.py)
  * same Format-A packet: 32*A5 | 16-byte preamble | id(4) | len(2) | crc32(4) | payload | 32*A5
  * same 4 sps, RRC alpha 0.35, 1 MS/s

FORWARD FRAME (Laptop 1 -> Laptop 2), everything needed is in-band:

  [PILOT 10000 BPSK][META x4 BPSK][SOUNDING 3 mods x 2 known packets][DATA slots in modulation M][PAD]

  META  : fixed 1024-byte JSON (always BPSK) with kind/name/size/sha256/packets,
          the data modulation M, number of data slots, round and sequence number.
  SOUND : known pseudo-random packets in BPSK, QPSK and 16-QAM. They let the receiver
          measure BER / EVM / CRC pass rate of each modulation on the real channel.
  DATA  : Format-A packets of the file, ids read from each packet header (so a repair
          frame can carry any subset of the missing packets).

REVERSE FRAME (Laptop 2 -> Laptop 1, explicit feedback on a second frequency):

  [PILOT 10000 BPSK][REPORT x3 BPSK]   REPORT = fixed 1024-byte JSON, packet id 0xFFFFFFFE.

Constellations (all unit average power, Gray coded):
  BPSK 0->+1, 1->-1 (identical to the original bpsk_symbols)
  QPSK  (b0,b1) -> ((1-2*b0) + j(1-2*b1))/sqrt2
  16QAM (b0 b1 | b2 b3): I from (b0,b1), Q from (b2,b3); 00->+3 01->+1 11->-1 10->-3, /sqrt10
  64QAM (b0 b1 b2 | b3 b4 b5): I from (b0,b1,b2), Q from (b3,b4,b5); b0 = sign (1 -> negative),
        (b1 b2) -> magnitude 10->1 11->3 01->5 00->7, all /sqrt42  (reflected Gray on each axis)

The modulation of every frame is announced in the always-BPSK META packets (4 repeats, CRC32),
so Laptop 2 detects BPSK/QPSK/16QAM/64QAM automatically from RF alone.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np

import pilot_spec as spec

SPS = spec.SPS
RATE = spec.SAMPLE_RATE
PILOT_SYMBOLS = spec.PILOT_SYMBOLS
GUARD = bytes([0xA5]) * 32
PREAMBLE = spec.PREAMBLE
OVERHEAD = 32 + 16 + 10 + 32
MAX_PAYLOAD = 1024
PACKET_BYTES = OVERHEAD + MAX_PAYLOAD
META_ID = 0xFFFFFFFF
FB_ID = 0xFFFFFFFE
META_REPEATS = 4
FB_REPEATS = 3
SOUND_PER_MOD = 2
SOUND_BASE_ID = 0xFFFF0000
PAD_SYMBOLS = 64
MAX_FILE_BYTES = 64_000_000  # large files use existing 1024-byte packets over multiple closed-loop RF rounds
PROTO_VERSION = 3
MAGIC = "ASDR-MM-V3"
FB_MAGIC = "ASDR-MM-FB-V3"

MODS = ("BPSK", "QPSK", "16QAM", "64QAM")
BPS = {"BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6}
EXTENSIONS = {
    "image": (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
    "audio": (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"),
    "video": (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"),
}
_S2 = 1.0 / math.sqrt(2.0)
_S10 = 1.0 / math.sqrt(10.0)
_S42 = 1.0 / math.sqrt(42.0)
_MAG64 = np.array([7.0, 5.0, 1.0, 3.0], np.float32)   # index = 2*b1 + b2


def normalize_mod(name: str) -> str:
    n = str(name).upper().replace("-", "").replace("_", "").replace(" ", "")
    if n in ("BPSK",):
        return "BPSK"
    if n in ("QPSK", "4QAM"):
        return "QPSK"
    if n in ("16QAM", "QAM16"):
        return "16QAM"
    if n in ("64QAM", "QAM64"):
        return "64QAM"
    raise ValueError(f"Unsupported modulation {name!r}; use BPSK, QPSK, 16QAM or 64QAM")


# ------------------------------------------------------------------ constellations
def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, np.uint8), bitorder="big")


def map_bits(bits, mod: str) -> np.ndarray:
    b = np.asarray(bits, np.uint8)
    if mod == "BPSK":
        return np.exp(1j * np.pi * b).astype(np.complex64)  # same as the original BPSK mapping
    if mod == "QPSK":
        b = b.reshape(-1, 2).astype(np.float32)
        return (((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) * _S2).astype(np.complex64)
    if mod == "16QAM":
        b = b.reshape(-1, 4).astype(np.float32)
        i = (1 - 2 * b[:, 0]) * (3 - 2 * b[:, 1])
        q = (1 - 2 * b[:, 2]) * (3 - 2 * b[:, 3])
        return ((i + 1j * q) * _S10).astype(np.complex64)
    if mod == "64QAM":
        b = b.reshape(-1, 6)
        i = (1 - 2.0 * b[:, 0]) * _MAG64[2 * b[:, 1] + b[:, 2]]
        q = (1 - 2.0 * b[:, 3]) * _MAG64[2 * b[:, 4] + b[:, 5]]
        return ((i + 1j * q) * _S42).astype(np.complex64)
    raise ValueError(mod)


def demap_bits(z, mod: str) -> np.ndarray:
    """Hard decisions for equalised, unit-power symbols -> bit array (uint8)."""
    z = np.asarray(z)
    if mod == "BPSK":
        return (z.real < 0).astype(np.uint8)
    if mod == "QPSK":
        out = np.empty((len(z), 2), np.uint8)
        out[:, 0] = z.real < 0
        out[:, 1] = z.imag < 0
        return out.reshape(-1)
    if mod == "16QAM":
        a = z.real / _S10
        c = z.imag / _S10
        out = np.empty((len(z), 4), np.uint8)
        out[:, 0] = a < 0
        out[:, 1] = np.abs(a) < 2
        out[:, 2] = c < 0
        out[:, 3] = np.abs(c) < 2
        return out.reshape(-1)
    if mod == "64QAM":
        a = z.real / _S42
        c = z.imag / _S42
        out = np.empty((len(z), 6), np.uint8)
        out[:, 0] = a < 0
        out[:, 1] = np.abs(a) < 4                       # magnitudes 1,3 -> 1 ; 5,7 -> 0
        out[:, 2] = np.abs(np.abs(a) - 4) < 2           # magnitudes 3,5 -> 1 ; 1,7 -> 0
        out[:, 3] = c < 0
        out[:, 4] = np.abs(c) < 4
        out[:, 5] = np.abs(np.abs(c) - 4) < 2
        return out.reshape(-1)
    raise ValueError(mod)


def air_pad(nbytes: int, mod: str) -> int:
    """Extra 0xA5 bytes appended on air so that a packet is a whole number of symbols.
    Only 64-QAM needs it (8*nbytes must be divisible by 6); BPSK/QPSK/16QAM never pad, so their
    waveforms are unchanged.  The receiver ignores the pad (it knows each packet's exact length)."""
    k = 0
    while (8 * (nbytes + k)) % BPS[mod]:
        k += 1
    return k


def bytes_to_symbols(data: bytes, mod: str) -> np.ndarray:
    data = bytes(data) + bytes([0xA5]) * air_pad(len(data), mod)
    return map_bits(bytes_to_bits(data), mod)


def symbols_per_bytes(nbytes: int, mod: str) -> int:
    return (nbytes + air_pad(nbytes, mod)) * 8 // BPS[mod]


# ------------------------------------------------------------------ Format-A packets
def packet_bytes(packet_id: int, payload: bytes) -> bytes:
    if not (0 <= packet_id <= 0xFFFFFFFF and 0 < len(payload) <= MAX_PAYLOAD):
        raise ValueError("Invalid Format-A packet id/payload length")
    return (GUARD + PREAMBLE + packet_id.to_bytes(4, "big") + len(payload).to_bytes(2, "big")
            + (zlib.crc32(payload) & 0xFFFFFFFF).to_bytes(4, "big") + payload + GUARD)


def extract_packet(data: bytes, exact_len: int | None = None):
    """Return (id, payload) if guards, preamble, length and CRC32 are all valid, else None."""
    if len(data) < OVERHEAD or data[:32] != GUARD or data[32:48] != PREAMBLE or data[-32:] != GUARD:
        return None
    if exact_len is not None and len(data) != exact_len:
        return None
    ident = int.from_bytes(data[48:52], "big")
    length = int.from_bytes(data[52:54], "big")
    crc = int.from_bytes(data[54:58], "big")
    if length < 1 or length > MAX_PAYLOAD or len(data) != OVERHEAD + length:
        return None
    payload = data[58:58 + length]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        return None
    return ident, payload


# ------------------------------------------------------------------ fixed JSON blobs
def pack_blob(obj: dict) -> bytes:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if len(raw) + 2 > MAX_PAYLOAD:
        raise ValueError("JSON blob too long for one packet")
    return len(raw).to_bytes(2, "big") + raw + bytes(MAX_PAYLOAD - 2 - len(raw))


def unpack_blob(payload: bytes):
    if len(payload) != MAX_PAYLOAD:
        return None
    n = int.from_bytes(payload[:2], "big")
    if not (2 < n <= MAX_PAYLOAD - 2) or any(payload[2 + n:]):
        return None
    try:
        obj = json.loads(payload[2:2 + n].decode("ascii"))
    except (ValueError, UnicodeError):
        return None
    return obj if isinstance(obj, dict) else None


# ------------------------------------------------------------------ file info / metadata
def kind_for_name(name: str) -> str:
    suffix = Path(name).suffix.lower()
    for kind, exts in EXTENSIONS.items():
        if suffix in exts:
            return kind
    raise ValueError("Unsupported file type; use an image, audio or video file: "
                     + ", ".join(e for v in EXTENSIONS.values() for e in v))


def total_packets(size: int) -> int:
    return math.ceil(size / MAX_PAYLOAD)


def last_payload_size(info: dict) -> int:
    return info["size"] - (info["packets"] - 1) * MAX_PAYLOAD


MAX_NAME_BYTES = 140


def safe_name(name: str) -> str:
    """Base file name limited to 140 UTF-8 bytes; only the STEM is shortened, the extension is never cut (E4).
    Names that already fit are returned unchanged, so the on-air metadata of normal files is identical to before."""
    base = Path(name).name
    suffix = Path(base).suffix
    stem = base[:len(base) - len(suffix)] if suffix else base
    room = MAX_NAME_BYTES - len(suffix.encode("utf-8", "ignore"))
    if room < 1:
        raise ValueError("File extension is too long")
    stem = stem.encode("utf-8", "ignore")[:room].decode("utf-8", "ignore")
    if not stem:
        raise ValueError("File name is empty")
    return stem + suffix


def make_info(name: str, data: bytes, mod: str, ids, rnd: int = 0, tx_seq: int = 0) -> dict:
    if not (1 <= len(data) <= MAX_FILE_BYTES):
        raise ValueError(f"File must be 1..{MAX_FILE_BYTES:,} bytes")
    kind = kind_for_name(name)
    fname = safe_name(name)
    n = total_packets(len(data))
    ids = sorted(int(i) for i in ids)
    if not ids or ids[0] < 0 or ids[-1] >= n or len(set(ids)) != len(ids):
        raise ValueError("Invalid packet id list")
    sha = hashlib.sha256(data).hexdigest()
    info = {"magic": MAGIC, "version": PROTO_VERSION, "kind": kind, "name": fname, "size": len(data),
            "sha256": sha, "packets": n, "chunk": MAX_PAYLOAD, "mod": normalize_mod(mod),
            "slots": len(ids), "has_last": (n - 1) in ids, "round": int(rnd),
            "tx_seq": int(tx_seq), "sound": SOUND_PER_MOD, "sess": sha[:16]}
    # E4: refuse here, before any RF, anything the receiver's validate_info() would silently reject.
    if validate_info(info) is None:
        raise ValueError("Metadata would be rejected by the receiver (file name, size or fields invalid)")
    pack_blob(info)          # raises ValueError if the metadata cannot fit one packet
    return info


def make_probe_info(name: str, data: bytes, tx_seq: int = 0) -> dict:
    """A valid in-band CHANNEL SOUNDING frame with NO user-file payload.

    Uses the real file SHA/session to bind reverse feedback to this particular
    transfer. Pilot + replicated metadata + known BPSK/QPSK/16-QAM sounding
    packets are transmitted; no file packets are put on air in the probe.
    """
    info = make_info(name, data, "BPSK", [0], rnd=-1, tx_seq=tx_seq)
    info.update(probe=True, slots=0, has_last=False)
    if validate_info(info) is None:
        raise ValueError("channel probe metadata invalid")
    pack_blob(info)
    return info


def validate_info(info):
    try:
        if info.get("magic") != MAGIC or info.get("version") != PROTO_VERSION:
            return None
        size, n, sha = info["size"], info["packets"], info["sha256"]
        if type(size) is not int or not (1 <= size <= MAX_FILE_BYTES):
            return None
        if type(n) is not int or n != total_packets(size) or info.get("chunk") != MAX_PAYLOAD:
            return None
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
            return None
        if info.get("sess") != sha[:16] or info.get("sound") != SOUND_PER_MOD:
            return None
        if info.get("mod") not in MODS or info.get("kind") not in EXTENSIONS:
            return None
        slots = info["slots"]
        # Explicit channel probe: normal file metadata + pilot and known sounding,
        # but ZERO file-data slots.  Normal frames still require at least one slot.
        probe = info.get("probe", False)
        if type(probe) is not bool:
            return None
        if type(slots) is not int or type(info.get("has_last")) is not bool:
            return None
        if probe:
            if slots != 0 or info["has_last"] is not False:
                return None
        elif not (1 <= slots <= n):
            return None
        if type(info.get("round")) is not int or type(info.get("tx_seq")) is not int:
            return None
        name = info.get("name")
        if not isinstance(name, str) or not (1 <= len(name) <= 140):
            return None
        if Path(name).name != name or name in (".", "..") or "\\" in name or "/" in name:
            return None
        if Path(name).suffix.lower() not in EXTENSIONS[info["kind"]]:
            return None
        return info
    except (KeyError, TypeError, AttributeError):
        return None


# ------------------------------------------------------------------ sounding packets
def sound_id(mod_index: int, i: int) -> int:
    return SOUND_BASE_ID + mod_index * 16 + i


def sound_payload(pid: int) -> bytes:
    out = b""
    c = 0
    while len(out) < MAX_PAYLOAD:
        out += hashlib.sha256(b"ASDR-SOUND" + pid.to_bytes(4, "big") + c.to_bytes(4, "big")).digest()
        c += 1
    return out[:MAX_PAYLOAD]


# ------------------------------------------------------------------ frame plan
def data_slot_bytes(info: dict, j: int) -> int:
    if info["has_last"] and j == info["slots"] - 1:
        return OVERHEAD + last_payload_size(info)
    return PACKET_BYTES


def plan(info: dict):
    """List of (role, mod, nbytes, start_symbol, packet_id|None) and the frame length in symbols."""
    items = []
    sym = PILOT_SYMBOLS
    for _ in range(META_REPEATS):
        items.append(("meta", "BPSK", PACKET_BYTES, sym, META_ID))
        sym += symbols_per_bytes(PACKET_BYTES, "BPSK")
    for mi, mod in enumerate(MODS):
        # Do not sound legacy 64-QAM in this three-modulation AI probe.
        if info.get("probe") and mod not in ("BPSK", "QPSK", "16QAM"):
            continue
        for i in range(info["sound"]):
            items.append(("sound", mod, PACKET_BYTES, sym, sound_id(mi, i)))
            sym += symbols_per_bytes(PACKET_BYTES, mod)
    for j in range(info["slots"]):
        nb = data_slot_bytes(info, j)
        items.append(("data", info["mod"], nb, sym, None))
        sym += symbols_per_bytes(nb, info["mod"])
    return items, sym + PAD_SYMBOLS


def frame_symbols(info: dict) -> int:
    return plan(info)[1]


def build_frame(info: dict, ids, data: bytes) -> np.ndarray:
    """Complex64 symbol stream of one forward frame (before pulse shaping)."""
    ids = sorted(int(i) for i in ids)
    if len(ids) != info["slots"]:
        raise ValueError("ids do not match info['slots']")
    items, _ = plan(info)
    meta_raw = packet_bytes(META_ID, pack_blob(info))
    parts = [spec.pilot_symbols()]
    j = 0
    for role, mod, nb, _start, pid in items:
        if role == "meta":
            raw = meta_raw
        elif role == "sound":
            raw = packet_bytes(pid, sound_payload(pid))
        else:
            k = ids[j]
            raw = packet_bytes(k, data[k * MAX_PAYLOAD:(k + 1) * MAX_PAYLOAD])
            j += 1
        if len(raw) != nb:
            raise ValueError("internal packet size mismatch")
        parts.append(bytes_to_symbols(raw, mod))
    parts.append(np.ones(PAD_SYMBOLS, np.complex64))
    out = np.concatenate(parts).astype(np.complex64)
    if len(out) != frame_symbols(info):
        raise ValueError("frame length mismatch")
    return out


# ------------------------------------------------------------------ feedback frames
def feedback_frame_symbols() -> int:
    return PILOT_SYMBOLS + FB_REPEATS * symbols_per_bytes(PACKET_BYTES, "BPSK") + PAD_SYMBOLS


def build_feedback_frame(report: dict) -> np.ndarray:
    raw = packet_bytes(FB_ID, pack_blob(report))
    parts = [spec.pilot_symbols()] + [bytes_to_symbols(raw, "BPSK") for _ in range(FB_REPEATS)]
    parts.append(np.ones(PAD_SYMBOLS, np.complex64))
    return np.concatenate(parts).astype(np.complex64)


def validate_report(rep):
    try:
        if rep.get("magic") != FB_MAGIC or rep.get("version") != PROTO_VERSION:
            return None
        if type(rep.get("seq")) is not int or not isinstance(rep.get("sess"), str):
            return None
        return rep
    except AttributeError:
        return None


def ranges_encode(ids, limit_chars: int = 600):
    """Sorted ids -> 'a-b,c' string, truncated to limit_chars. Returns (text, truncated)."""
    ids = sorted(set(int(i) for i in ids))
    parts = []
    i = 0
    used = 0
    truncated = False
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        piece = str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}"
        if used + len(piece) + 1 > limit_chars:
            truncated = True
            break
        parts.append(piece)
        used += len(piece) + 1
        i = j + 1
    return ",".join(parts), truncated


def fit_missing_text(base: dict, ids):
    """E2: encode the missing-packet ranges so the COMPLETE report always fits one 1024-byte blob.
    `base` is the report without the 'missing' and 'trunc' keys.  Returns (text, truncated).
    Never returns an empty text for a non-empty id list (the transmitter would read that as 'nothing missing')."""
    ids = sorted(set(int(i) for i in ids))

    def size(text, trunc):
        rep = dict(base, missing=text, trunc=trunc)
        return len(json.dumps(rep, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii"))

    cap = MAX_PAYLOAD - 2
    limit = cap - size("", True)
    while limit >= 24:
        text, trunc = ranges_encode(ids, limit)
        if (text or not ids) and size(text, trunc) <= cap:
            return text, trunc
        limit -= 8
    raise ValueError("feedback report cannot be made to fit one packet")


def ranges_decode(text: str, n: int):
    out = []
    if not text:
        return out
    for piece in text.split(","):
        a, _, b = piece.partition("-")
        lo = int(a)
        hi = int(b) if b else lo
        if not (0 <= lo <= hi < n):
            raise ValueError("range outside packet count")
        out.extend(range(lo, hi + 1))
    return out
