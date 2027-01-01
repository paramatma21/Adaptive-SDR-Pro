from dataclasses import replace

import pytest

from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.packet import MacPacket, MacPacketCodec, PacketKind
from adaptive_sdr.security import (
    DeviceIdentity, TrustStore, accept_offer, create_offer, finish_handshake)
from adaptive_sdr.security.channel import SecureChannel
from adaptive_sdr.security.packet import SecureMacPacketCodec, SecurePacketHandler
from adaptive_sdr.security.replay import ReplayWindow


def paired_channels():
    alice = DeviceIdentity.generate("alice")
    bob = DeviceIdentity.generate("bob")
    alice_trust = TrustStore({"bob": bob.public_key_bytes})
    bob_trust = TrustStore({"alice": alice.public_key_bytes})
    offer, alice_ephemeral = create_offer(alice, nonce=b"A" * 32)
    response, bob_channel = accept_offer(offer, bob, bob_trust, nonce=b"B" * 32)
    alice_channel = finish_handshake(offer, response, alice_ephemeral, alice_trust)
    return alice, bob, alice_channel, bob_channel


def test_mutual_authentication_and_bidirectional_encryption():
    _, _, a, b = paired_channels()
    wire = a.encrypt(b"image payload", b"image")
    assert b.decrypt(wire, b"image") == b"image payload"
    reply = b.encrypt(b"ack", b"control")
    assert a.decrypt(reply, b"control") == b"ack"


def test_unknown_identity_and_tampered_handshake_are_rejected():
    alice = DeviceIdentity.generate("alice")
    bob = DeviceIdentity.generate("bob")
    offer, ephemeral = create_offer(alice, nonce=b"A" * 32)
    with pytest.raises(ValueError, match="not trusted"):
        accept_offer(offer, bob, TrustStore())
    bob_trust = TrustStore({"alice": alice.public_key_bytes})
    response, _ = accept_offer(offer, bob, bob_trust, nonce=b"B" * 32)
    altered = type(response)(response.device_id, response.ephemeral_public_key,
                             b"C" * 32, response.offer_hash, response.signature)
    with pytest.raises(ValueError, match="signature"):
        finish_handshake(offer, altered, ephemeral, TrustStore({"bob": bob.public_key_bytes}))


def test_handshake_wire_roundtrip_and_offer_binding():
    alice, bob, a, b = paired_channels()
    offer, eph = create_offer(alice, nonce=b"C" * 32)
    assert type(offer).decode(offer.encode()) == offer
    response, _ = accept_offer(offer, bob, TrustStore({"alice": alice.public_key_bytes}), nonce=b"D" * 32)
    assert type(response).decode(response.encode()) == response
    other, _ = create_offer(alice, nonce=b"E" * 32)
    with pytest.raises(ValueError, match="does not match"):
        finish_handshake(other, response, eph, TrustStore({"bob": bob.public_key_bytes}))


def test_encrypted_identity_export_and_import():
    identity = DeviceIdentity.generate("radio-1")
    pem = identity.export_encrypted_pem(b"correct horse battery")
    restored = DeviceIdentity.from_encrypted_pem("radio-1", pem, b"correct horse battery")
    assert restored.public_key_bytes == identity.public_key_bytes
    assert restored.fingerprint == identity.fingerprint
    with pytest.raises(Exception):
        DeviceIdentity.from_encrypted_pem("radio-1", pem, b"wrong password")


def test_trust_store_prevents_silent_key_replacement():
    first = DeviceIdentity.generate("node")
    second = DeviceIdentity.generate("node")
    store = TrustStore({"node": first.public_key_bytes})
    with pytest.raises(ValueError, match="re-pinning"):
        store.add("node", second.public_key_bytes)
    assert store.verify("node", b"test", first.sign(b"test"))


def test_replay_window_accepts_reordering_but_rejects_duplicate_and_stale():
    window = ReplayWindow(width=8)
    assert window.accept(10)
    assert window.accept(8)
    assert not window.accept(8)
    assert window.accept(11)
    assert not window.accept(2)
    assert window.snapshot().accepted == 3
    assert window.snapshot().duplicates == 1
    assert window.snapshot().stale == 1


def test_secure_channel_rejects_tampering_and_wrong_associated_data():
    _, _, a, b = paired_channels()
    wire = a.encrypt(b"secret", b"header")
    changed = wire[:-1] + bytes([wire[-1] ^ 1])
    with pytest.raises(ValueError, match="authentication"):
        b.decrypt(changed, b"header")
    with pytest.raises(ValueError, match="authentication"):
        b.decrypt(wire, b"wrong-header")
    assert b.decrypt(wire, b"header") == b"secret"


def test_secure_channel_rejects_replayed_ciphertext():
    _, _, a, b = paired_channels()
    wire = a.encrypt(b"once")
    assert b.decrypt(wire) == b"once"
    with pytest.raises(ValueError, match="replayed"):
        b.decrypt(wire)


def test_mac_payload_secure_wrapper_preserves_packet_metadata():
    _, _, a, b = paired_channels()
    packet = MacPacket(11, 22, 100, 4, PacketKind.DATA, DeliveryPolicy.RELIABLE, b"media")
    handler = SecurePacketHandler()
    protected = handler.protect(packet, a)
    assert protected.payload != packet.payload
    assert handler.unprotect(protected, b) == packet


def test_secure_mac_packet_authenticates_header_identity():
    _, _, a, b = paired_channels()
    packet = MacPacket(11, 22, 100, 4, PacketKind.DATA, DeliveryPolicy.RELIABLE, b"media")
    handler = SecurePacketHandler()
    protected = handler.protect(packet, a)
    altered = replace(protected, packet_id=101)
    with pytest.raises(ValueError, match="authentication"):
        handler.unprotect(altered, b)



def test_secure_mac_wire_codec_encrypts_and_roundtrips_complete_mac_packets():
    _, _, alice_channel, bob_channel = paired_channels()
    alice_codec = SecureMacPacketCodec(alice_channel, MacPacketCodec())
    bob_codec = SecureMacPacketCodec(bob_channel, MacPacketCodec())
    packet = MacPacket(11, 22, 101, 7, PacketKind.DATA,
                       DeliveryPolicy.RELIABLE, b"multimedia payload")

    wire = alice_codec.encode(packet)

    assert b"multimedia payload" not in wire
    assert bob_codec.decode(wire) == packet


def test_secure_mac_wire_codec_rejects_replay_and_never_falls_back_to_plaintext():
    _, _, alice_channel, bob_channel = paired_channels()
    alice_codec = SecureMacPacketCodec(alice_channel)
    bob_codec = SecureMacPacketCodec(bob_channel)
    packet = MacPacket(11, 22, 102, 7, PacketKind.DATA,
                       DeliveryPolicy.RELIABLE, b"one delivery payload is at least thirty bytes")
    wire = alice_codec.encode(packet)

    assert bob_codec.decode(wire) == packet
    with pytest.raises(ValueError, match="replayed"):
        bob_codec.decode(wire)

    plain_codec = MacPacketCodec()
    plain_wire = plain_codec.encode(packet)
    with pytest.raises(ValueError, match="authentication"):
        bob_codec.decode(plain_wire)
