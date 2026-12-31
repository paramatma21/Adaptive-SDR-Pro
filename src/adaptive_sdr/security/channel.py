"""AES-256-GCM secure channel and authenticated X25519 key derivation."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from adaptive_sdr.security.replay import ReplayWindow

_MAX_SEQUENCE = 2**64 - 1
_DOMAIN = b"Adaptive-SDR-Pro/secure-session/v1"


def generate_ephemeral_keypair() -> X25519PrivateKey:
    return X25519PrivateKey.generate()


def raw_public_key(key: X25519PrivateKey | X25519PublicKey) -> bytes:
    public = key.public_key() if isinstance(key, X25519PrivateKey) else key
    if not isinstance(public, X25519PublicKey):
        raise ValueError("expected X25519 key")
    return public.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


@dataclass(frozen=True, slots=True)
class SecureChannelStats:
    sent: int
    received: int
    replay_rejected: int


class SecureChannel:
    """Directional AES-GCM keys; wire format is uint64 sequence || ciphertext+tag."""
    def __init__(self, send_key: bytes, receive_key: bytes, session_id: bytes,
                 replay_window: int = 1024):
        if not all(isinstance(k, bytes) and len(k) == 32 for k in (send_key, receive_key)):
            raise ValueError("AES-256 keys must be 32 bytes")
        if not isinstance(session_id, bytes) or not 16 <= len(session_id) <= 64:
            raise ValueError("session_id must contain 16..64 bytes")
        self._send = AESGCM(send_key)
        self._receive = AESGCM(receive_key)
        self.session_id = session_id
        self._send_sequence = 0
        self._replay = ReplayWindow(replay_window)
        self._sent = self._received = self._replay_rejected = 0

    def encrypt(self, plaintext: bytes, associated_data: bytes = b"") -> bytes:
        if not isinstance(plaintext, bytes) or not isinstance(associated_data, bytes):
            raise ValueError("plaintext and associated_data must be bytes")
        if self._send_sequence >= _MAX_SEQUENCE:
            raise OverflowError("secure session sequence exhausted; establish a new session")
        self._send_sequence += 1
        seq = self._send_sequence
        nonce = b"\0" * 4 + seq.to_bytes(8, "big")
        aad = self.session_id + seq.to_bytes(8, "big") + associated_data
        ciphertext = self._send.encrypt(nonce, plaintext, aad)
        self._sent += 1
        return seq.to_bytes(8, "big") + ciphertext

    def decrypt(self, wire: bytes, associated_data: bytes = b"") -> bytes:
        if not isinstance(wire, bytes) or len(wire) < 8 + 16 or not isinstance(associated_data, bytes):
            raise ValueError("invalid secure packet")
        seq = int.from_bytes(wire[:8], "big")
        if not self._replay.would_accept(seq):
            self._replay_rejected += 1
            raise ValueError("replayed or stale secure packet")
        nonce = b"\0" * 4 + seq.to_bytes(8, "big")
        aad = self.session_id + wire[:8] + associated_data
        try:
            plaintext = self._receive.decrypt(nonce, wire[8:], aad)
        except Exception as exc:
            raise ValueError("secure packet authentication failed") from exc
        if not self._replay.accept(seq):
            self._replay_rejected += 1
            raise ValueError("replayed or stale secure packet")
        self._received += 1
        return plaintext

    @property
    def stats(self) -> SecureChannelStats:
        return SecureChannelStats(self._sent, self._received, self._replay_rejected)


def derive_secure_channels(local_private: X25519PrivateKey, peer_public_bytes: bytes,
                           transcript: bytes, session_id: bytes, local_device_id: str,
                           peer_device_id: str, initiator: bool) -> SecureChannel:
    """Derive opposite directional keys from a mutually authenticated transcript."""
    if not isinstance(local_private, X25519PrivateKey):
        raise ValueError("expected local X25519 private key")
    if not isinstance(peer_public_bytes, bytes) or len(peer_public_bytes) != 32:
        raise ValueError("peer X25519 public key must be 32 bytes")
    if not isinstance(transcript, bytes) or not transcript:
        raise ValueError("non-empty authenticated transcript required")
    if not isinstance(initiator, bool) or not local_device_id or not peer_device_id:
        raise ValueError("invalid session endpoint identity")
    shared = local_private.exchange(X25519PublicKey.from_public_bytes(peer_public_bytes))
    salt = hashlib.sha256(_DOMAIN + session_id + transcript).digest()
    info = _DOMAIN + b"\0".join(sorted((local_device_id.encode(), peer_device_id.encode())))
    material = HKDF(algorithm=hashes.SHA256(), length=64, salt=salt, info=info).derive(shared)
    first, second = material[:32], material[32:]
    return SecureChannel(first, second, session_id) if initiator else SecureChannel(second, first, session_id)
