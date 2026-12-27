"""Phase 9.5: bounded session-scoped data fragmentation and reassembly.

No ACKs, packet sequencing, retransmission, scheduling or hardware operations.
The application owns transport and serializes calls on each endpoint.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import struct
import zlib

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, ServiceRequest, ServiceIndication, UINT32_MAX, UINT64_MAX,
    _timestamp, _uint)
from adaptive_sdr.mac.connection import ConnectionEndpoint
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind
from adaptive_sdr.phy.advanced_frame import MAX_PAYLOAD

_MAGIC = b"AFRG"
_VERSION = 1
_HEADER = struct.Struct("!4sBBH16sQIII")
FRAGMENT_HEADER_BYTES = _HEADER.size
FRAGMENT_OVERHEAD_BYTES = MAC_OVERHEAD_BYTES + FRAGMENT_HEADER_BYTES
MIN_FRAGMENT_PDU_BYTES = FRAGMENT_OVERHEAD_BYTES + 1


@dataclass(frozen=True, slots=True)
class DataFragment:
    session_id: bytes
    message_id: int
    total_bytes: int
    offset: int
    sdu_crc32: int
    payload: bytes

    def __post_init__(self):
        if not isinstance(self.session_id, bytes) or len(self.session_id) != 16:
            raise ValueError("expected 16-byte session ID")
        _uint(self.message_id, UINT64_MAX, "message ID")
        _uint(self.total_bytes, UINT32_MAX, "SDU length")
        _uint(self.offset, UINT32_MAX, "fragment offset")
        _uint(self.sdu_crc32, UINT32_MAX, "SDU CRC")
        if not self.message_id or not self.total_bytes:
            raise ValueError("nonzero message ID and SDU length required")
        if (not isinstance(self.payload, bytes) or not self.payload
                or len(self.payload) > MAX_PAYLOAD - FRAGMENT_OVERHEAD_BYTES
                or self.offset + len(self.payload) > self.total_bytes):
            raise ValueError("invalid fragment payload or offset")

    def encode(self) -> bytes:
        return _HEADER.pack(_MAGIC, _VERSION, 0, 0, self.session_id,
                            self.message_id, self.total_bytes, self.offset,
                            self.sdu_crc32) + self.payload

    @classmethod
    def decode(cls, body: bytes):
        if not isinstance(body, bytes) or len(body) <= _HEADER.size:
            raise ValueError("truncated fragment")
        magic, version, flags, reserved, session, mid, total, offset, crc = _HEADER.unpack_from(body)
        if magic != _MAGIC or version != _VERSION or flags or reserved:
            raise ValueError("unsupported fragment header")
        return cls(session, mid, total, offset, crc, body[_HEADER.size:])

    @staticmethod
    def _packet_id(source, destination, stream_id, policy, body):
        fields = struct.pack("!IIIB", source, destination, stream_id,
                             int(policy == DeliveryPolicy.RELIABLE))
        return int.from_bytes(
            hashlib.sha256(b"ASDR-fragment-v1" + fields + body).digest()[:8], "big")

    def to_packet(self, source: int, destination: int, stream_id: int,
                  policy: DeliveryPolicy) -> MacPacket:
        body = self.encode()
        # MacPacket validates addresses, stream ID and policy. Validate before
        # packing so callers consistently receive ValueError for bad fields.
        packet = MacPacket(source, destination, 0, stream_id, PacketKind.DATA, policy, body)
        if packet.broadcast:
            raise ValueError("data fragments require a unicast peer")
        return MacPacket(source, destination, self._packet_id(source, destination, stream_id,
                         policy, body), stream_id, PacketKind.DATA, policy, body)

    @classmethod
    def from_packet(cls, packet: MacPacket):
        if not isinstance(packet, MacPacket) or packet.kind != PacketKind.DATA or packet.broadcast:
            raise ValueError("not a unicast data fragment")
        fragment = cls.decode(packet.payload)
        expected = cls._packet_id(packet.source, packet.destination, packet.stream_id,
                                  packet.policy, packet.payload)
        if packet.packet_id != expected:
            raise ValueError("fragment packet ID mismatch")
        return fragment


@dataclass(frozen=True, slots=True)
class FragmentationConfig:
    max_fragments_per_message: int = 4096
    max_inflight_messages: int = 16
    max_reserved_bytes: int = 4 * 1024 * 1024
    reassembly_timeout_ns: int = 10_000_000_000
    recent_id_limit: int = 4096
    recent_id_ttl_ns: int = 60_000_000_000

    def __post_init__(self):
        for value, name in (
            (self.max_fragments_per_message, "fragment limit"),
            (self.max_inflight_messages, "inflight limit"),
            (self.max_reserved_bytes, "reserved byte limit"),
            (self.reassembly_timeout_ns, "reassembly timeout"),
            (self.recent_id_limit, "recent ID limit"),
            (self.recent_id_ttl_ns, "recent ID retention"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"invalid {name}")


@dataclass(frozen=True, slots=True)
class FragmentedSdu:
    request_id: int
    message_id: int
    packets: tuple[MacPacket, ...]


@dataclass(frozen=True, slots=True)
class ReassembledSdu:
    message_id: int
    policy: DeliveryPolicy
    indication: ServiceIndication


@dataclass(frozen=True, slots=True)
class ReassemblySnapshot:
    active: bool
    inflight_messages: int
    reserved_bytes: int
    buffered_bytes: int
    recent_ids: int
    completed_messages: int
    expired_messages: int
    conflicting_messages: int
    checksum_failures: int
    duplicate_packets: int
    rejected_packets: int
    capacity_rejections: int
    cancelled_messages: int


@dataclass(slots=True)
class _Partial:
    stream_id: int
    policy: DeliveryPolicy
    total_bytes: int
    checksum: int
    expected_fragments: int
    deadline_ns: int
    pieces: dict[int, bytes] = field(default_factory=dict)
    buffered_bytes: int = 0

    def matches(self, packet, fragment):
        return (self.stream_id == packet.stream_id and self.policy == packet.policy
                and self.total_bytes == fragment.total_bytes and self.checksum == fragment.sdu_crc32)


class FragmentationEndpoint:
    """One instance for the life of an established local connection session.

    fragment() produces a bounded tuple of PDUs, not a delivery confirmation.
    on_packet() accepts a CRC-validated, locally admitted MAC DATA packet and
    returns a service indication only after exact complete SDU reconstruction.
    """

    def __init__(self, endpoint: ConnectionEndpoint, config: FragmentationConfig | None = None,
                 *, reserved_overhead_bytes: int = 0):
        if not isinstance(endpoint, ConnectionEndpoint) or endpoint.session is None:
            raise ValueError("fragmentation requires an established connection")
        if config is not None and not isinstance(config, FragmentationConfig):
            raise ValueError("expected fragmentation config")
        self._endpoint = endpoint
        self._session = endpoint.session
        self._session_bytes = bytes.fromhex(self._session.session_id)
        self.config = config if config is not None else FragmentationConfig()
        if type(reserved_overhead_bytes) is not int or reserved_overhead_bytes < 0:
            raise ValueError("invalid reserved overhead")
        self.reserved_overhead_bytes = reserved_overhead_bytes
        self.fragment_payload_bytes = (self._session.agreed_pdu_bytes - FRAGMENT_OVERHEAD_BYTES
                                       - reserved_overhead_bytes)
        if self.fragment_payload_bytes < 1:
            raise ValueError("negotiated PDU limit too small for data fragmentation")
        self._last_time = endpoint._claim_fragmentation(self._session)
        self._active = True
        self._message_id = 0
        self._partial: dict[int, _Partial] = {}
        self._recent: OrderedDict[int, int] = OrderedDict()
        self._reserved = self._buffered = 0
        self._completed = self._expired = self._conflicts = self._checksum_failures = 0
        self._duplicates = self._rejected = self._capacity_rejections = self._cancelled = 0

    def _remove(self, mid):
        partial = self._partial.pop(mid)
        self._reserved -= partial.total_bytes
        self._buffered -= partial.buffered_bytes
        return partial

    def _remember(self, mid, now_ns):
        self._recent[mid] = now_ns + self.config.recent_id_ttl_ns
        self._recent.move_to_end(mid)
        while len(self._recent) > self.config.recent_id_limit:
            self._recent.popitem(last=False)

    def _advance(self, now_ns):
        _timestamp(now_ns, "fragmentation clock")
        if now_ns < self._last_time:
            raise ValueError("fragmentation clock moved backwards")
        self._last_time = now_ns
        if not self._active or self._endpoint.session is not self._session:
            self._active = False
            self._cancelled += len(self._partial)
            self._partial.clear()
            self._recent.clear()
            self._reserved = self._buffered = 0
            return False
        while self._recent and next(iter(self._recent.values())) <= now_ns:
            self._recent.popitem(last=False)
        for mid, partial in tuple(self._partial.items()):
            if now_ns >= partial.deadline_ns:
                self._remove(mid)
                self._expired += 1
                self._remember(mid, now_ns)
        return True

    def _count(self, total):
        return (total + self.fragment_payload_bytes - 1) // self.fragment_payload_bytes

    def _prepare_fragments(self, request: ServiceRequest, now_ns: int):
        """Validate and split once; caller commits the ID after packaging.

        Private shared TX path for standalone and sequenced fragmentation.
        Only the outer envelope needed by the caller is constructed.
        """
        if not self._advance(now_ns):
            raise ValueError("fragmentation session closed")
        self._endpoint.limits.check_request(request)
        if request.submitted_ns > now_ns:
            raise ValueError("request submitted after fragmentation time")
        total = len(request.payload)
        if total > UINT32_MAX or self._count(total) > self.config.max_fragments_per_message:
            raise ValueError("SDU exceeds fragment count or wire length limit")
        if self._message_id == UINT64_MAX:
            raise OverflowError("message ID space exhausted; establish a new session")
        mid = self._message_id + 1
        checksum = zlib.crc32(request.payload) & UINT32_MAX
        cap = self.fragment_payload_bytes
        fragments = (
            DataFragment(self._session_bytes, mid, total, offset, checksum,
                         request.payload[offset:offset+cap])
            for offset in range(0, total, cap))
        return mid, fragments

    def fragment(self, request: ServiceRequest, now_ns: int) -> FragmentedSdu:
        mid, fragments = self._prepare_fragments(request, now_ns)
        packets = tuple(f.to_packet(self._endpoint.local_address,
                                   self._endpoint.peer_address,
                                   request.stream_id, request.policy)
                        for f in fragments)
        self._message_id = mid
        return FragmentedSdu(request.request_id, mid, packets)

    def _reject(self, capacity=False):
        self._rejected += 1
        if capacity:
            self._capacity_rejections += 1
        return None

    def _conflict(self, mid, now_ns):
        self._remove(mid)
        self._remember(mid, now_ns)
        self._conflicts += 1
        return self._reject()

    def _validate_packet(self, packet: MacPacket) -> DataFragment:
        """Validate stateless admission, shared with the sequencing layer."""
        fragment = DataFragment.from_packet(packet)
        self._validate_fragment(packet, fragment, packet.wire_size+self.reserved_overhead_bytes)
        return fragment

    def _validate_fragment(self, packet: MacPacket, fragment: DataFragment, wire_size: int):
        """Shared stateless geometry check after outer identity validation."""
        if (packet.source != self._endpoint.peer_address
                or packet.destination != self._endpoint.local_address
                or wire_size > self._session.agreed_pdu_bytes):
            raise ValueError("invalid fragment packet addresses or size")
        cap = self.fragment_payload_bytes
        if (fragment.session_id != self._session_bytes
                or fragment.total_bytes > self._endpoint.limits.max_sdu_bytes
                or fragment.offset % cap
                or len(fragment.payload) != min(cap, fragment.total_bytes - fragment.offset)
                or self._count(fragment.total_bytes) > self.config.max_fragments_per_message):
            raise ValueError("invalid fragment session, geometry or admission limit")

    def on_packet(self, packet: MacPacket, now_ns: int) -> ReassembledSdu | None:
        if not self._advance(now_ns):
            return None
        try:
            fragment = self._validate_packet(packet)
        except ValueError:
            return self._reject()
        return self._accept_fragment(packet, fragment, now_ns)

    def _accept_fragment(self, packet: MacPacket, fragment: DataFragment, now_ns: int):
        """Internal reassembly only, after advance and outer/geometry checks."""
        cap = self.fragment_payload_bytes
        mid = fragment.message_id
        if mid in self._recent:
            self._duplicates += 1
            return None
        partial = self._partial.get(mid)
        if partial is None:
            if (len(self._partial) >= self.config.max_inflight_messages
                    or self._reserved + fragment.total_bytes > self.config.max_reserved_bytes):
                return self._reject(capacity=True)
            partial = _Partial(packet.stream_id, packet.policy, fragment.total_bytes,
                               fragment.sdu_crc32, self._count(fragment.total_bytes),
                               now_ns + self.config.reassembly_timeout_ns)
            self._partial[mid] = partial
            self._reserved += fragment.total_bytes
        elif not partial.matches(packet, fragment):
            return self._conflict(mid, now_ns)
        previous = partial.pieces.get(fragment.offset)
        if previous is not None:
            if previous != fragment.payload:
                return self._conflict(mid, now_ns)
            self._duplicates += 1
            return None
        partial.pieces[fragment.offset] = fragment.payload
        partial.buffered_bytes += len(fragment.payload)
        self._buffered += len(fragment.payload)
        if len(partial.pieces) != partial.expected_fragments:
            return None
        # Canonical offsets, lengths and uniqueness guarantee complete coverage.
        payload = b"".join(partial.pieces[offset] for offset in range(0, partial.total_bytes, cap))
        self._remove(mid)
        self._remember(mid, now_ns)
        if len(payload) != partial.total_bytes or zlib.crc32(payload) & UINT32_MAX != partial.checksum:
            self._checksum_failures += 1
            return self._reject()
        self._completed += 1
        return ReassembledSdu(mid, partial.policy, ServiceIndication(partial.stream_id, payload, now_ns))

    def snapshot(self, now_ns: int) -> ReassemblySnapshot:
        self._advance(now_ns)
        return ReassemblySnapshot(
            self._active, len(self._partial), self._reserved, self._buffered,
            len(self._recent), self._completed, self._expired, self._conflicts,
            self._checksum_failures, self._duplicates, self._rejected,
            self._capacity_rejections, self._cancelled)
