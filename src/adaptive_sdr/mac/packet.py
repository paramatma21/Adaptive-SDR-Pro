"""Phase 9.2: versioned, addressable MAC PDUs over the existing PHY.

This is an experimental protocol belonging to Adaptive-SDR-Pro, not an
IEEE 802.11 or Ethernet wire format. CRC is accidental-error detection.
"""
from dataclasses import dataclass
from enum import IntEnum
import struct
import zlib

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, MacLimits, UINT32_MAX, UINT64_MAX, _uint)
from adaptive_sdr.phy.advanced_frame import MAX_PAYLOAD

MAC_MAGIC = b"AMAC"
MAC_VERSION = 1
BROADCAST_ADDRESS = UINT32_MAX
UNASSIGNED_ADDRESS = 0
_HEADER = struct.Struct("!4sBBHIIQII")
_CRC = struct.Struct("!I")
MAC_HEADER_BYTES = _HEADER.size
MAC_CRC_BYTES = _CRC.size
MAC_OVERHEAD_BYTES = MAC_HEADER_BYTES + MAC_CRC_BYTES
_RELIABLE_FLAG = 1
_KNOWN_FLAGS = _RELIABLE_FLAG


class PacketKind(IntEnum):
    DATA = 1
    CONTROL = 2


class MacPacketError(ValueError):
    """Malformed/unsupported MAC PDU; no application delivery is implied."""


def validate_unicast(address: int) -> None:
    _uint(address, UINT32_MAX, "MAC address")
    if address in (UNASSIGNED_ADDRESS, BROADCAST_ADDRESS):
        raise ValueError("unicast MAC address required")


@dataclass(frozen=True, slots=True)
class MacPacket:
    source: int
    destination: int
    packet_id: int
    stream_id: int
    kind: PacketKind
    policy: DeliveryPolicy
    payload: bytes

    def __post_init__(self):
        validate_unicast(self.source)
        _uint(self.destination, UINT32_MAX, "destination address")
        if self.destination == UNASSIGNED_ADDRESS:
            raise ValueError("unassigned destination")
        if self.source == self.destination:
            raise ValueError("source and destination must differ")
        _uint(self.packet_id, UINT64_MAX, "MAC packet ID")
        _uint(self.stream_id, UINT32_MAX, "stream ID")
        if not isinstance(self.kind, PacketKind):
            raise ValueError("invalid MAC packet kind")
        if not isinstance(self.policy, DeliveryPolicy):
            raise ValueError("invalid MAC delivery policy")
        if self.destination == BROADCAST_ADDRESS and self.policy != DeliveryPolicy.BEST_EFFORT:
            raise ValueError("broadcast requires best-effort policy")
        if not isinstance(self.payload, bytes) or len(self.payload) > MAX_PAYLOAD-MAC_OVERHEAD_BYTES:
            raise ValueError("invalid MAC body size or type")
        if self.kind == PacketKind.DATA and not self.payload:
            raise ValueError("empty DATA body")

    @property
    def identity(self) -> tuple[int, int]:
        """Source-qualified ID; session scope/deduplication come later."""
        return self.source, self.packet_id

    @property
    def wire_size(self) -> int:
        return MAC_OVERHEAD_BYTES + len(self.payload)

    @property
    def broadcast(self) -> bool:
        return self.destination == BROADCAST_ADDRESS


class MacPacketCodec:
    """Canonical network-byte-order packet serialization and strict parsing."""

    def __init__(self, limits: MacLimits | None = None):
        if limits is not None and not isinstance(limits, MacLimits):
            raise ValueError("expected MAC limits")
        self.limits = limits if limits is not None else MacLimits()
        if self.limits.max_pdu_bytes <= MAC_OVERHEAD_BYTES:
            raise ValueError("MAC PDU limit cannot carry a DATA body")

    @property
    def max_body_bytes(self) -> int:
        return self.limits.max_pdu_bytes-MAC_OVERHEAD_BYTES

    def encode(self, packet: MacPacket) -> bytes:
        if not isinstance(packet, MacPacket):
            raise ValueError("expected MAC packet")
        if packet.wire_size > self.limits.max_pdu_bytes:
            raise MacPacketError("MAC PDU exceeds configured limit")
        flags = _RELIABLE_FLAG if packet.policy == DeliveryPolicy.RELIABLE else 0
        header = _HEADER.pack(MAC_MAGIC, MAC_VERSION, int(packet.kind), flags,
                              packet.source, packet.destination, packet.packet_id,
                              packet.stream_id, len(packet.payload))
        raw = header + packet.payload
        return raw + _CRC.pack(zlib.crc32(raw) & UINT32_MAX)

    def decode(self, wire: bytes) -> MacPacket:
        if not isinstance(wire, bytes):
            raise MacPacketError("MAC PDU must be immutable bytes")
        if not MAC_OVERHEAD_BYTES <= len(wire) <= self.limits.max_pdu_bytes:
            raise MacPacketError("invalid MAC PDU length")
        magic, version, kind, flags, src, dst, pid, stream, length = _HEADER.unpack_from(wire)
        if magic != MAC_MAGIC or version != MAC_VERSION:
            raise MacPacketError("unsupported MAC magic or version")
        if flags & ~_KNOWN_FLAGS:
            raise MacPacketError("unknown MAC flag")
        if length > self.max_body_bytes or len(wire) != MAC_OVERHEAD_BYTES + length:
            raise MacPacketError("MAC body length mismatch")
        expected, = _CRC.unpack_from(wire, len(wire)-MAC_CRC_BYTES)
        if zlib.crc32(wire[:-MAC_CRC_BYTES]) & UINT32_MAX != expected:
            raise MacPacketError("MAC CRC mismatch")
        try:
            packet_kind = PacketKind(kind)
            policy = DeliveryPolicy.RELIABLE if flags & _RELIABLE_FLAG else DeliveryPolicy.BEST_EFFORT
            return MacPacket(src, dst, pid, stream, packet_kind, policy,
                             wire[MAC_HEADER_BYTES:-MAC_CRC_BYTES])
        except ValueError as exc:
            raise MacPacketError(f"invalid MAC header/body: {exc}") from exc
