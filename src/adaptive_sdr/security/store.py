"""Encrypted local device identity and explicit peer-pin persistence."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile

from adaptive_sdr.security.identity import DeviceIdentity, TrustStore


class DeviceCredentialStore:
    """Persist an encrypted Ed25519 identity and explicitly pinned peer keys.

    The private key is always stored as password-encrypted PKCS#8 PEM. Peer
    public keys are not secret, but their fingerprints are verified on import.
    No password is stored or generated automatically.
    """

    def __init__(self, path: str | Path, identity: DeviceIdentity,
                 trusted_peers: dict[str, bytes] | None = None) -> None:
        if not isinstance(identity, DeviceIdentity):
            raise ValueError("expected a DeviceIdentity")
        self.path = Path(path).expanduser()
        self.identity = identity
        self._trusted_peers = dict(trusted_peers or {})
        self.trust_store = TrustStore(self._trusted_peers)

    @classmethod
    def open(cls, path: str | Path, *, device_id: str,
             password: bytes, create: bool = True) -> "DeviceCredentialStore":
        if not isinstance(password, bytes) or len(password) < 12:
            raise ValueError("identity password must contain at least 12 bytes")
        destination = Path(path).expanduser()
        if destination.exists():
            try:
                data = json.loads(destination.read_text(encoding="utf-8"))
                if set(data) != {"version", "device_id", "private_key_pem", "trusted_peers"}:
                    raise ValueError
                if data["version"] != 1 or data["device_id"] != device_id:
                    raise ValueError("credential store identity does not match this device")
                pem = base64.b64decode(data["private_key_pem"], validate=True)
                trusted = {
                    peer_id: base64.b64decode(key, validate=True)
                    for peer_id, key in data["trusted_peers"].items()
                }
                identity = DeviceIdentity.from_encrypted_pem(device_id, pem, password)
                return cls(destination, identity, trusted)
            except Exception as exc:
                if isinstance(exc, ValueError) and str(exc) == "credential store identity does not match this device":
                    raise
                raise ValueError("unable to load encrypted device credential store") from exc
        if not create:
            raise FileNotFoundError(destination)
        store = cls(destination, DeviceIdentity.generate(device_id))
        store._write(password)
        return store

    def _write(self, password: bytes) -> None:
        if not isinstance(password, bytes) or len(password) < 12:
            raise ValueError("identity password must contain at least 12 bytes")
        payload = {
            "version": 1,
            "device_id": self.identity.device_id,
            "private_key_pem": base64.b64encode(
                self.identity.export_encrypted_pem(password)
            ).decode("ascii"),
            "trusted_peers": {
                peer_id: base64.b64encode(key).decode("ascii")
                for peer_id, key in sorted(self._trusted_peers.items())
            },
        }
        destination = self.path
        destination.parent.mkdir(parents=True, exist_ok=True)
        rendered = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
        try:
            if os.name != "nt":
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(rendered)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def trust_peer(self, device_id: str, public_key: bytes, *, password: bytes) -> str:
        fingerprint = self.trust_store.add(device_id, public_key)
        self._trusted_peers[device_id] = public_key
        self._write(password)
        return fingerprint

    def export_public_identity(self) -> bytes:
        public_key = self.identity.public_key_bytes
        payload = {
            "version": 1,
            "device_id": self.identity.device_id,
            "public_key": base64.b64encode(public_key).decode("ascii"),
            "fingerprint": hashlib.sha256(public_key).hexdigest(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def import_peer_identity(self, encoded: bytes, *, password: bytes) -> str:
        if not isinstance(encoded, bytes) or not encoded:
            raise ValueError("peer identity must be nonempty bytes")
        try:
            data = json.loads(encoded)
            if set(data) != {"version", "device_id", "public_key", "fingerprint"} or data["version"] != 1:
                raise ValueError
            public_key = base64.b64decode(data["public_key"], validate=True)
            fingerprint = hashlib.sha256(public_key).hexdigest()
            if fingerprint != data["fingerprint"]:
                raise ValueError("peer identity fingerprint mismatch")
        except Exception as exc:
            raise ValueError("invalid peer identity document") from exc
        return self.trust_peer(data["device_id"], public_key, password=password)
