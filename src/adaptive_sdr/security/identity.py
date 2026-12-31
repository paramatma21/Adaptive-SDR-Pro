"""Device identity and explicit public-key trust management."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Mapping

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def _device_id(value: str) -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 128:
        raise ValueError("device_id must be a non-empty UTF-8 string of at most 128 bytes")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError("device_id contains control characters")
    return value


@dataclass(frozen=True, slots=True)
class DeviceIdentity:
    """Ed25519 device identity. Private key material is never exposed as bytes."""
    device_id: str
    _private_key: Ed25519PrivateKey = field(repr=False, compare=False)

    def __post_init__(self):
        _device_id(self.device_id)
        if not isinstance(self._private_key, Ed25519PrivateKey):
            raise ValueError("expected an Ed25519 private key")

    @classmethod
    def generate(cls, device_id: str) -> "DeviceIdentity":
        return cls(_device_id(device_id), Ed25519PrivateKey.generate())

    @classmethod
    def from_encrypted_pem(cls, device_id: str, pem: bytes, password: bytes) -> "DeviceIdentity":
        if not isinstance(pem, bytes) or not isinstance(password, bytes) or not password:
            raise ValueError("encrypted PEM and non-empty password bytes are required")
        key = serialization.load_pem_private_key(pem, password=password)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("stored key is not Ed25519")
        return cls(_device_id(device_id), key)

    @property
    def public_key_bytes(self) -> bytes:
        return self._private_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.public_key_bytes).hexdigest()

    def sign(self, message: bytes) -> bytes:
        if not isinstance(message, bytes):
            raise ValueError("message must be bytes")
        return self._private_key.sign(message)

    def export_encrypted_pem(self, password: bytes) -> bytes:
        if not isinstance(password, bytes) or len(password) < 12:
            raise ValueError("password must contain at least 12 bytes")
        return self._private_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(password))


class TrustStore:
    """Explicit pin store; discovery never silently establishes trust."""
    def __init__(self, trusted: Mapping[str, bytes] | None = None):
        self._keys: dict[str, bytes] = {}
        if trusted:
            for device_id, public_key in trusted.items():
                self.add(device_id, public_key)

    def add(self, device_id: str, public_key: bytes) -> str:
        device_id = _device_id(device_id)
        if not isinstance(public_key, bytes) or len(public_key) != 32:
            raise ValueError("Ed25519 public key must be exactly 32 bytes")
        Ed25519PublicKey.from_public_bytes(public_key)
        old = self._keys.get(device_id)
        if old is not None and old != public_key:
            raise ValueError("device identity key changed; explicit re-pinning required")
        self._keys[device_id] = public_key
        return hashlib.sha256(public_key).hexdigest()

    def remove(self, device_id: str) -> bool:
        return self._keys.pop(_device_id(device_id), None) is not None

    def fingerprint(self, device_id: str) -> str | None:
        key = self._keys.get(_device_id(device_id))
        return hashlib.sha256(key).hexdigest() if key is not None else None

    def verify(self, device_id: str, message: bytes, signature: bytes) -> bool:
        key = self._keys.get(_device_id(device_id))
        if key is None:
            return False
        try:
            Ed25519PublicKey.from_public_bytes(key).verify(signature, message)
            return True
        except Exception:
            return False

    def contains(self, device_id: str) -> bool:
        return _device_id(device_id) in self._keys
