"""Mutually authenticated X25519 session establishment using pinned Ed25519 identities."""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
from dataclasses import dataclass

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from adaptive_sdr.security.channel import (
    SecureChannel, derive_secure_channels, generate_ephemeral_keypair, raw_public_key)
from adaptive_sdr.security.identity import DeviceIdentity, TrustStore

_DOMAIN = b"Adaptive-SDR-Pro/handshake/v1"


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _unb64(value: str, expected: int) -> bytes:
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception as exc:
        raise ValueError("invalid handshake base64 field") from exc
    if len(raw) != expected:
        raise ValueError("invalid handshake field length")
    return raw


@dataclass(frozen=True, slots=True)
class HandshakeOffer:
    device_id: str
    ephemeral_public_key: bytes
    nonce: bytes
    signature: bytes

    def unsigned_bytes(self) -> bytes:
        return _canonical({"device_id": self.device_id, "ephemeral": _b64(self.ephemeral_public_key),
                           "nonce": _b64(self.nonce), "version": 1})

    def encode(self) -> bytes:
        return _canonical({"device_id": self.device_id, "ephemeral": _b64(self.ephemeral_public_key),
                           "nonce": _b64(self.nonce), "signature": _b64(self.signature), "version": 1})

    @classmethod
    def decode(cls, raw: bytes) -> "HandshakeOffer":
        try:
            obj = json.loads(raw)
            if set(obj) != {"device_id", "ephemeral", "nonce", "signature", "version"} or obj["version"] != 1:
                raise ValueError
            return cls(obj["device_id"], _unb64(obj["ephemeral"], 32),
                       _unb64(obj["nonce"], 32), _unb64(obj["signature"], 64))
        except Exception as exc:
            raise ValueError("invalid handshake offer") from exc


@dataclass(frozen=True, slots=True)
class HandshakeResponse:
    device_id: str
    ephemeral_public_key: bytes
    nonce: bytes
    offer_hash: bytes
    signature: bytes

    def unsigned_bytes(self) -> bytes:
        return _canonical({"device_id": self.device_id, "ephemeral": _b64(self.ephemeral_public_key),
                           "nonce": _b64(self.nonce), "offer_hash": _b64(self.offer_hash), "version": 1})

    def encode(self) -> bytes:
        return _canonical({"device_id": self.device_id, "ephemeral": _b64(self.ephemeral_public_key),
                           "nonce": _b64(self.nonce), "offer_hash": _b64(self.offer_hash),
                           "signature": _b64(self.signature), "version": 1})

    @classmethod
    def decode(cls, raw: bytes) -> "HandshakeResponse":
        try:
            obj = json.loads(raw)
            if set(obj) != {"device_id", "ephemeral", "nonce", "offer_hash", "signature", "version"} or obj["version"] != 1:
                raise ValueError
            return cls(obj["device_id"], _unb64(obj["ephemeral"], 32),
                       _unb64(obj["nonce"], 32), _unb64(obj["offer_hash"], 32),
                       _unb64(obj["signature"], 64))
        except Exception as exc:
            raise ValueError("invalid handshake response") from exc


def create_offer(identity: DeviceIdentity, ephemeral_private: X25519PrivateKey | None = None,
                 nonce: bytes | None = None) -> tuple[HandshakeOffer, X25519PrivateKey]:
    if not isinstance(identity, DeviceIdentity):
        raise ValueError("expected device identity")
    ephemeral = ephemeral_private or generate_ephemeral_keypair()
    if not isinstance(ephemeral, X25519PrivateKey):
        raise ValueError("expected X25519 ephemeral private key")
    nonce = secrets.token_bytes(32) if nonce is None else nonce
    if not isinstance(nonce, bytes) or len(nonce) != 32:
        raise ValueError("handshake nonce must be 32 bytes")
    unsigned = HandshakeOffer(identity.device_id, raw_public_key(ephemeral), nonce, b"")
    offer = HandshakeOffer(identity.device_id, unsigned.ephemeral_public_key, nonce,
                           identity.sign(_DOMAIN + b"/offer" + unsigned.unsigned_bytes()))
    return offer, ephemeral


def accept_offer(offer: HandshakeOffer, identity: DeviceIdentity, trust_store: TrustStore,
                 ephemeral_private: X25519PrivateKey | None = None,
                 nonce: bytes | None = None) -> tuple[HandshakeResponse, SecureChannel]:
    if not isinstance(offer, HandshakeOffer) or not isinstance(identity, DeviceIdentity) or not isinstance(trust_store, TrustStore):
        raise ValueError("invalid handshake inputs")
    if offer.device_id == identity.device_id:
        raise ValueError("self-connections are not allowed")
    if not trust_store.verify(offer.device_id, _DOMAIN + b"/offer" + offer.unsigned_bytes(), offer.signature):
        raise ValueError("initiator is not trusted or offer signature is invalid")
    ephemeral = ephemeral_private or generate_ephemeral_keypair()
    if not isinstance(ephemeral, X25519PrivateKey):
        raise ValueError("expected X25519 ephemeral private key")
    nonce = secrets.token_bytes(32) if nonce is None else nonce
    if not isinstance(nonce, bytes) or len(nonce) != 32:
        raise ValueError("handshake nonce must be 32 bytes")
    offer_wire = offer.encode()
    offer_hash = hashlib.sha256(offer_wire).digest()
    unsigned = HandshakeResponse(identity.device_id, raw_public_key(ephemeral), nonce, offer_hash, b"")
    signature = identity.sign(_DOMAIN + b"/response" + offer_wire + unsigned.unsigned_bytes())
    response = HandshakeResponse(identity.device_id, unsigned.ephemeral_public_key, nonce, offer_hash, signature)
    transcript = offer_wire + response.encode()
    session_id = hashlib.sha256(_DOMAIN + transcript).digest()
    channel = derive_secure_channels(ephemeral, offer.ephemeral_public_key, transcript,
                                     session_id, identity.device_id, offer.device_id, False)
    return response, channel


def finish_handshake(offer: HandshakeOffer, response: HandshakeResponse,
                     ephemeral_private: X25519PrivateKey, trust_store: TrustStore) -> SecureChannel:
    if not isinstance(offer, HandshakeOffer) or not isinstance(response, HandshakeResponse):
        raise ValueError("invalid handshake messages")
    if not isinstance(ephemeral_private, X25519PrivateKey) or not isinstance(trust_store, TrustStore):
        raise ValueError("invalid handshake completion inputs")
    offer_wire = offer.encode()
    unsigned = response.unsigned_bytes()
    if response.offer_hash != hashlib.sha256(offer_wire).digest():
        raise ValueError("response does not match this offer")
    if not trust_store.verify(response.device_id, _DOMAIN + b"/response" + offer_wire + unsigned,
                              response.signature):
        raise ValueError("responder is not trusted or response signature is invalid")
    transcript = offer_wire + response.encode()
    session_id = hashlib.sha256(_DOMAIN + transcript).digest()
    return derive_secure_channels(ephemeral_private, response.ephemeral_public_key, transcript,
                                  session_id, offer.device_id, response.device_id, True)
