"""Mutual device authentication over an established MAC/TDD control path."""
from __future__ import annotations

import hashlib
import struct
import time

from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.security.channel import SecureChannel
from adaptive_sdr.security.handshake import (
    HandshakeOffer, HandshakeResponse, accept_offer, create_offer, finish_handshake,
)
from adaptive_sdr.security.identity import DeviceIdentity, TrustStore

_MAGIC = b"ASDH"
_VERSION = 1
_OFFER = 1
_RESPONSE = 2
_HEADER = struct.Struct("!4sBBH")
_SESSION_DOMAIN = b"Adaptive-SDR-Pro/secure-mac-binding/v1"
_SESSION_ID_BYTES = 16


def _control_packet(source: int, destination: int, kind: int, body: bytes) -> MacPacket:
    if kind not in (_OFFER, _RESPONSE) or not isinstance(body, bytes) or not body:
        raise ValueError("invalid secure handshake control message")
    payload = _HEADER.pack(_MAGIC, _VERSION, kind, 0) + body
    packet_id = int.from_bytes(hashlib.sha256(
        b"Adaptive-SDR-Pro/secure-control/v1"
        + struct.pack("!II", source, destination) + payload
    ).digest()[:8], "big")
    return MacPacket(
        source, destination, packet_id, 0, PacketKind.CONTROL,
        DeliveryPolicy.BEST_EFFORT, payload,
    )


def _decode_control(packet: MacPacket, source: int, destination: int):
    if (not isinstance(packet, MacPacket) or packet.source != source
            or packet.destination != destination
            or packet.kind != PacketKind.CONTROL
            or packet.policy != DeliveryPolicy.BEST_EFFORT
            or packet.stream_id != 0 or packet.broadcast
            or len(packet.payload) <= _HEADER.size):
        raise ValueError("invalid secure handshake control packet")
    magic, version, kind, reserved = _HEADER.unpack_from(packet.payload)
    if magic != _MAGIC or version != _VERSION or reserved or kind not in (_OFFER, _RESPONSE):
        raise ValueError("unsupported secure handshake control packet")
    expected = _control_packet(source, destination, kind, packet.payload[_HEADER.size:])
    if packet.packet_id != expected.packet_id:
        raise ValueError("secure handshake control packet ID mismatch")
    return kind, packet.payload[_HEADER.size:]


class UhdSecurePeerHandshake:
    """Exchange signed Ed25519/X25519 credentials over a connected TDD peer.

    Both peers must already have completed the MAC association handshake and
    must explicitly pin the other peer's Ed25519 public key in TrustStore.
    The returned SecureChannel is directional and is ready for
    SecureTddScheduledPort. No trust is created automatically.
    """

    @staticmethod
    def establish(
        connection: ConnectionEndpoint,
        radio_endpoint,
        identity: DeviceIdentity,
        trust_store: TrustStore,
        *,
        timeout_s: float = 15.0,
        expected_peer_device_id: str | None = None,
    ) -> SecureChannel:
        from math import isfinite

        if not isinstance(connection, ConnectionEndpoint) or connection.session is None:
            raise ValueError("secure handshake requires an established MAC session")
        if not isinstance(identity, DeviceIdentity) or not isinstance(trust_store, TrustStore):
            raise ValueError("local identity and explicit peer TrustStore are required")
        if identity.device_id == "":
            raise ValueError("invalid local device identity")
        if expected_peer_device_id is not None and (
            not isinstance(expected_peer_device_id, str) or not expected_peer_device_id
        ):
            raise ValueError("expected_peer_device_id must be a nonempty string")
        if not callable(getattr(radio_endpoint, "send_packet", None)) or not callable(
            getattr(radio_endpoint, "receive_peer_slot", None)
        ):
            raise ValueError("radio endpoint must provide timed TDD send and receive")
        port = radio_endpoint.port
        if (port.local_address != connection.local_address
                or port.peer_address != connection.peer_address
                or port.scheduler.role != connection.role):
            raise ValueError("radio endpoint does not match the established MAC peer")
        if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                or not isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("timeout_s must be positive and finite")

        deadline = time.monotonic() + timeout_s
        sequence = 0
        local, peer = connection.local_address, connection.peer_address

        if connection.role == ConnectionRole.INITIATOR:
            offer, ephemeral = create_offer(identity)
            session_binding = bytes.fromhex(connection.session.session_id)
            if len(session_binding) != _SESSION_ID_BYTES:
                raise ValueError("unexpected MAC session identifier length")
            offer_wire = offer.encode()
            offer_signature = identity.sign(_SESSION_DOMAIN + session_binding + offer_wire)
            offer_body = session_binding + offer_wire + offer_signature
            outbound = _control_packet(local, peer, _OFFER, offer_body)
            while time.monotonic() < deadline:
                radio_endpoint.send_packet(
                    outbound, phy_sequence=sequence,
                    modulation="BPSK", coding="repetition",
                )
                sequence = (sequence + 1) & 0xFFFFFFFF
                reception = radio_endpoint.receive_peer_slot(timeout=0.25)
                for accepted in reception.result.accepted:
                    packet = accepted.packet
                    if packet.source != peer or packet.destination != local:
                        continue
                    try:
                        kind, body = _decode_control(packet, peer, local)
                    except ValueError:
                        continue
                    if kind != _RESPONSE:
                        continue
                    if len(body) <= _SESSION_ID_BYTES + 64:
                        raise ValueError("truncated session-bound secure response")
                    bound_session = body[:_SESSION_ID_BYTES]
                    response_wire = body[_SESSION_ID_BYTES:-64]
                    binding_signature = body[-64:]
                    if bound_session != session_binding:
                        raise ValueError("secure response belongs to another MAC session")
                    if not trust_store.verify(
                        HandshakeResponse.decode(response_wire).device_id,
                        _SESSION_DOMAIN + session_binding + offer_wire + response_wire,
                        binding_signature,
                    ):
                        raise ValueError("peer did not authenticate this MAC session")
                    response = HandshakeResponse.decode(response_wire)
                    if (expected_peer_device_id is not None
                            and response.device_id != expected_peer_device_id):
                        raise ValueError("authenticated responder identity does not match the selected peer")
                    return finish_handshake(offer, response, ephemeral, trust_store)
            raise TimeoutError("authenticated peer response was not received")

        if connection.role != ConnectionRole.RESPONDER:
            raise ValueError("unsupported MAC peer role")

        while time.monotonic() < deadline:
            reception = radio_endpoint.receive_peer_slot(timeout=0.25)
            for accepted in reception.result.accepted:
                packet = accepted.packet
                if packet.source != peer or packet.destination != local:
                    continue
                try:
                    kind, body = _decode_control(packet, peer, local)
                except ValueError:
                    continue
                if kind != _OFFER:
                    continue
                if len(body) <= _SESSION_ID_BYTES + 64:
                    raise ValueError("truncated session-bound secure offer")
                bound_session = body[:_SESSION_ID_BYTES]
                offer_wire = body[_SESSION_ID_BYTES:-64]
                binding_signature = body[-64:]
                expected_session = bytes.fromhex(connection.session.session_id)
                if bound_session != expected_session:
                    raise ValueError("secure offer belongs to another MAC session")
                offer = HandshakeOffer.decode(offer_wire)
                if (expected_peer_device_id is not None
                        and offer.device_id != expected_peer_device_id):
                    raise ValueError("authenticated initiator identity does not match the selected peer")
                if not trust_store.verify(
                    offer.device_id,
                    _SESSION_DOMAIN + expected_session + offer_wire,
                    binding_signature,
                ):
                    raise ValueError("initiator did not authenticate this MAC session")
                response, channel = accept_offer(offer, identity, trust_store)
                response_wire = response.encode()
                response_signature = identity.sign(
                    _SESSION_DOMAIN + expected_session + offer_wire + response_wire
                )
                response_body = expected_session + response_wire + response_signature
                outbound = _control_packet(local, peer, _RESPONSE, response_body)
                radio_endpoint.send_packet(
                    outbound, phy_sequence=sequence,
                    modulation="BPSK", coding="repetition",
                )
                return channel
        raise TimeoutError("authenticated peer offer was not received")
