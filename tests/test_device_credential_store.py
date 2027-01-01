import json

import pytest

from adaptive_sdr.security import DeviceCredentialStore


PASSWORD = b"correct horse battery staple"


def test_credential_store_encrypts_local_identity_and_pins_peer(tmp_path):
    alice_path = tmp_path / "alice" / "identity.json"
    bob_path = tmp_path / "bob" / "identity.json"
    alice = DeviceCredentialStore.open(
        alice_path, device_id="alice", password=PASSWORD
    )
    bob = DeviceCredentialStore.open(
        bob_path, device_id="bob", password=PASSWORD
    )

    alice_fingerprint = alice.import_peer_identity(
        bob.export_public_identity(), password=PASSWORD
    )
    bob_fingerprint = bob.import_peer_identity(
        alice.export_public_identity(), password=PASSWORD
    )

    assert alice.trust_store.fingerprint("bob") == alice_fingerprint
    assert bob.trust_store.fingerprint("alice") == bob_fingerprint
    assert alice.trust_store.contains("bob")
    assert bob.trust_store.contains("alice")

    stored = json.loads(alice_path.read_text(encoding="utf-8"))
    assert stored["version"] == 1
    assert "PRIVATE KEY" not in alice_path.read_text(encoding="utf-8")
    restored = DeviceCredentialStore.open(
        alice_path, device_id="alice", password=PASSWORD, create=False
    )
    assert restored.identity.public_key_bytes == alice.identity.public_key_bytes
    assert restored.trust_store.fingerprint("bob") == alice_fingerprint


def test_credential_store_requires_correct_password_and_explicit_trust(tmp_path):
    path = tmp_path / "identity.json"
    store = DeviceCredentialStore.open(path, device_id="radio-a", password=PASSWORD)

    with pytest.raises(ValueError, match="credential store"):
        DeviceCredentialStore.open(
            path, device_id="radio-a", password=b"incorrect password"
        )
    with pytest.raises(ValueError, match="identity"):
        DeviceCredentialStore.open(
            path, device_id="radio-b", password=PASSWORD
        )
    assert not store.trust_store.contains("unknown-peer")


def test_credential_store_rejects_tampered_peer_fingerprint(tmp_path):
    alice = DeviceCredentialStore.open(
        tmp_path / "alice.json", device_id="alice", password=PASSWORD
    )
    bob = DeviceCredentialStore.open(
        tmp_path / "bob.json", device_id="bob", password=PASSWORD
    )
    document = json.loads(bob.export_public_identity())
    document["fingerprint"] = "0" * 64

    with pytest.raises(ValueError, match="invalid peer identity"):
        alice.import_peer_identity(
            json.dumps(document).encode("utf-8"), password=PASSWORD
        )
