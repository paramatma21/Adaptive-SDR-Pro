"""Optional protection of the radio link. Enabled when ASDR_KEY_FILE is set on BOTH laptops.

Media bytes are AES-256-GCM encrypted before packetisation. Frame metadata and feedback reports carry
HMAC-SHA256 tags. File name, size and modulation remain visible on air.
"""
import hashlib, hmac, json, os
from pathlib import Path

MAGIC = b"ASEF"


def key():
    path = os.environ.get("ASDR_KEY_FILE", "").strip()
    if not path:
        return None
    raw = bytes.fromhex(Path(path).read_text().strip())
    if len(raw) != 32:
        raise ValueError("key file must hold 64 hex characters")
    return raw


def _sub(k, label):
    return hmac.new(k, label, hashlib.sha256).digest()


def encrypt(data: bytes) -> bytes:
    k = key()
    if k is None:
        return data
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(_sub(k, b"media")).encrypt(nonce, data, MAGIC)


def decrypt(blob: bytes) -> bytes:
    """Raises if the data was not sealed with this key or was altered."""
    k = key()
    if k is None:
        return blob
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if blob[:4] != MAGIC:
        raise ValueError("unencrypted data while a key is configured")
    return AESGCM(_sub(k, b"media")).decrypt(blob[4:16], blob[16:], MAGIC)


def _tag(k, obj, kind):
    body = {n: v for n, v in obj.items() if n != "mac"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(_sub(k, kind.encode()), text, hashlib.sha256).hexdigest()[:32]


def sign(obj: dict, kind: str) -> dict:
    k = key()
    if k is not None:
        obj["mac"] = _tag(k, obj, kind)
    return obj


def verify(obj: dict, kind: str) -> bool:
    k = key()
    return k is None or hmac.compare_digest(str(obj.get("mac", "")), _tag(k, obj, kind))
