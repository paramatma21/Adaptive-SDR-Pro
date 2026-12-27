"""Phase 9.6 — session-scoped packet sequencing and bounded gap tracking.

Uses the existing MAC CRC, addressing, established-session and fragment
formats. No ACKs, retransmission, congestion window or RF scheduling.
"""
from dataclasses import dataclass
from enum import Enum
import hashlib
import struct

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, ServiceRequest, UINT64_MAX, _uint)
from adaptive_sdr.mac.connection import ConnectionEndpoint
from adaptive_sdr.mac.fragmentation import (
    DataFragment, FragmentationConfig, FragmentationEndpoint, ReassembledSdu,
    ReassemblySnapshot, FRAGMENT_OVERHEAD_BYTES)
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.phy.advanced_frame import MAX_PAYLOAD

_MAGIC = b"ASEQ"
_VERSION = 1
_HEADER = struct.Struct("!4sBBHQ")
SEQUENCE_HEADER_BYTES = _HEADER.size
SEQUENCED_OVERHEAD_BYTES = FRAGMENT_OVERHEAD_BYTES + SEQUENCE_HEADER_BYTES
MIN_SEQUENCED_PDU_BYTES = SEQUENCED_OVERHEAD_BYTES + 1
MAX_OBSERVATION_WINDOW = 65536


@dataclass(frozen=True, slots=True)
class SequencedFragment:
    sequence: int
    fragment: DataFragment

    def __post_init__(self):
        _uint(self.sequence, UINT64_MAX, "packet sequence")
        if not self.sequence:
            raise ValueError("sequence zero is reserved")
        if not isinstance(self.fragment, DataFragment):
            raise ValueError("expected a data fragment")
        if len(self.fragment.payload) > MAX_PAYLOAD - SEQUENCED_OVERHEAD_BYTES:
            raise ValueError("sequenced fragment exceeds PHY payload limit")

    def encode(self) -> bytes:
        return _HEADER.pack(_MAGIC, _VERSION, 0, 0, self.sequence) + self.fragment.encode()

    @classmethod
    def decode(cls, body: bytes):
        if not isinstance(body, bytes) or len(body) <= _HEADER.size:
            raise ValueError("truncated sequenced fragment")
        magic, version, flags, reserved, sequence = _HEADER.unpack_from(body)
        if magic != _MAGIC or version != _VERSION or flags or reserved:
            raise ValueError("unsupported sequence header")
        return cls(sequence, DataFragment.decode(body[_HEADER.size:]))

    @staticmethod
    def _packet_id(source, destination, stream_id, policy, body):
        fields = struct.pack("!IIIB", source, destination, stream_id,
                             int(policy == DeliveryPolicy.RELIABLE))
        return int.from_bytes(
            hashlib.sha256(b"ASDR-sequence-v1" + fields + body).digest()[:8], "big")

    def to_packet(self, source: int, destination: int, stream_id: int,
                  policy: DeliveryPolicy) -> MacPacket:
        body = self.encode()
        packet = MacPacket(source, destination, 0, stream_id, PacketKind.DATA, policy, body)
        if packet.broadcast:
            raise ValueError("sequenced fragments require a unicast peer")
        return MacPacket(source, destination, self._packet_id(
            source, destination, stream_id, policy, body), stream_id,
            PacketKind.DATA, policy, body)

    @classmethod
    def from_packet(cls, packet: MacPacket):
        if not isinstance(packet, MacPacket) or packet.kind != PacketKind.DATA or packet.broadcast:
            raise ValueError("not a unicast sequenced data packet")
        envelope = cls.decode(packet.payload)
        expected = cls._packet_id(packet.source, packet.destination, packet.stream_id,
                                  packet.policy, packet.payload)
        if packet.packet_id != expected:
            raise ValueError("sequenced packet ID mismatch")
        return envelope

    def inner_packet(self, packet: MacPacket) -> MacPacket:
        """Reconstruct the canonical Phase 9.5 packet from admitted fields."""
        return self.fragment.to_packet(packet.source, packet.destination,
                                       packet.stream_id, packet.policy)


class SequenceDisposition(str, Enum):
    IN_ORDER = "in_order"
    GAP = "gap"
    OUT_OF_ORDER = "out_of_order"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"
    STALE = "stale"
    INVALID = "invalid"
    CAPACITY_REJECTED = "capacity_rejected"
    CLOSED = "closed"

    @property
    def is_new(self):
        return self in (SequenceDisposition.IN_ORDER, SequenceDisposition.GAP,
                        SequenceDisposition.OUT_OF_ORDER)


@dataclass(frozen=True, slots=True)
class SequencingConfig:
    observation_window: int = 4096

    def __post_init__(self):
        if (type(self.observation_window) is not int
                or not 1 <= self.observation_window <= MAX_OBSERVATION_WINDOW):
            raise ValueError("invalid sequence observation window")


@dataclass(frozen=True, slots=True)
class SequenceWindowSnapshot:
    highest_seen: int
    retained_from: int
    contiguous_through: int
    unique_packets: int
    gap_arrivals: int
    reordered_packets: int
    duplicates: int
    conflicts: int
    stale_packets: int
    missing_ranges: tuple[tuple[int, int], ...]
    aged_out_missing: int

    @property
    def retained_missing(self) -> int:
        return sum(end-start+1 for start, end in self.missing_ranges)


class SequenceWindow:
    """Bounded receive observation history; not an ARQ send/receive window.

    Bits index distances below highest_seen. A fixed-size ring retains
    fingerprints for distinguishing duplicate packets from conflicts.
    A forward jump is handled without iterating through an unbounded gap.
    """

    def __init__(self, config: SequencingConfig | None = None):
        if config is not None and not isinstance(config, SequencingConfig):
            raise ValueError("expected sequencing configuration")
        self.config = config if config is not None else SequencingConfig()
        self._size = self.config.observation_window
        self._mask_limit = (1 << self._size) - 1
        self._bits = 0
        self._fingerprints: list[tuple[int, int] | None] = [None] * self._size
        self._highest = self._contiguous = self._unique = 0
        self._gaps = self._reordered = self._duplicates = self._conflicts = self._stale = 0
        self._aged_missing = 0

    @property
    def _floor(self):
        return max(1, self._highest-self._size+1)

    def classify(self, sequence: int, packet_id: int) -> SequenceDisposition:
        """Inspect without recording; caller may first check admission."""
        _uint(sequence, UINT64_MAX, "packet sequence")
        _uint(packet_id, UINT64_MAX, "packet ID")
        if not sequence:
            raise ValueError("sequence zero is reserved")
        if sequence < self._floor:
            return SequenceDisposition.STALE
        if sequence > self._highest:
            return (SequenceDisposition.IN_ORDER if sequence == self._highest+1
                    else SequenceDisposition.GAP)
        if self._bits & (1 << (self._highest-sequence)):
            entry = self._fingerprints[sequence % self._size]
            return (SequenceDisposition.DUPLICATE if entry == (sequence, packet_id)
                    else SequenceDisposition.CONFLICT)
        return SequenceDisposition.OUT_OF_ORDER

    def observe(self, sequence: int, packet_id: int) -> SequenceDisposition:
        status = self.classify(sequence, packet_id)
        if not status.is_new:
            if status == SequenceDisposition.DUPLICATE:
                self._duplicates += 1
            elif status == SequenceDisposition.CONFLICT:
                self._conflicts += 1
            else:
                self._stale += 1
            return status
        if sequence > self._highest:
            old_floor = self._floor
            shift = sequence - self._highest
            new_floor = max(1, sequence-self._size+1)
            retained_old = self._bits & ((1 << max(0, self._size-shift))-1)
            # Aged span includes skipped numbers that were never retained
            # during a large jump. Count only actually observed old bits.
            aged_seen = self._bits.bit_count() - retained_old.bit_count()
            self._aged_missing += new_floor-old_floor-aged_seen
            self._bits = ((self._bits << shift) & self._mask_limit
                          if shift < self._size else 0) | 1
            self._highest = sequence
        else:
            self._bits |= 1 << (self._highest-sequence)
        self._fingerprints[sequence % self._size] = (sequence, packet_id)
        self._unique += 1
        if status == SequenceDisposition.GAP:
            self._gaps += 1
        elif status == SequenceDisposition.OUT_OF_ORDER:
            self._reordered += 1
        # Once a missing number ages out, the true contiguous prefix
        # cannot advance across it. Never acknowledge a skipped number.
        while (self._floor <= self._contiguous+1 <= self._highest
               and self._bits & (1 << (self._highest-self._contiguous-1))):
            self._contiguous += 1
        return status

    def snapshot(self) -> SequenceWindowSnapshot:
        missing = []
        start = None
        for seq in range(self._floor, self._highest+1):
            if self._bits & (1 << (self._highest-seq)):
                if start is not None:
                    missing.append((start,seq-1))
                    start = None
            elif start is None:
                start = seq
        if start is not None:
            missing.append((start,self._highest))
        return SequenceWindowSnapshot(
            self._highest,self._floor,self._contiguous,self._unique,self._gaps,
            self._reordered,self._duplicates,self._conflicts,self._stale,
            tuple(missing),self._aged_missing)


@dataclass(frozen=True, slots=True)
class SequencedSdu:
    request_id: int
    message_id: int
    first_sequence: int
    last_sequence: int
    packets: tuple[MacPacket, ...]


@dataclass(frozen=True, slots=True)
class SequencedReceive:
    disposition: SequenceDisposition
    sequence: int | None = None
    message: ReassembledSdu | None = None
    reassembly_rejected: bool = False


@dataclass(frozen=True, slots=True)
class SequencingSnapshot:
    active: bool
    last_generated_sequence: int
    invalid_packets: int
    capacity_rejections: int
    window: SequenceWindowSnapshot
    reassembly: ReassemblySnapshot


class SequencedFragmentationEndpoint:
    """Integrated data path, one instance per established local session.

    Independent per-direction packet numbers start at 1 and never wrap.
    Unique in-window packets are passed immediately to fragmentation; there
    is no head-of-line blocking on a missing sequence. Transport is external.
    """

    def __init__(self, endpoint: ConnectionEndpoint,
                 config: SequencingConfig | None = None,
                 fragmentation_config: FragmentationConfig | None = None):
        if config is not None and not isinstance(config, SequencingConfig):
            raise ValueError("expected sequencing configuration")
        self._window = SequenceWindow(config)
        # Own the sole fragmentation instance; reserve 16 bytes before splitting
        # so the final sequenced PDU never exceeds the negotiated MTU.
        self._fragments = FragmentationEndpoint(endpoint, fragmentation_config,
                                                 reserved_overhead_bytes=SEQUENCE_HEADER_BYTES)
        self._last_tx_sequence = self._invalid = self._capacity_rejected = 0

    @property
    def fragment_payload_bytes(self):
        return self._fragments.fragment_payload_bytes

    def fragment(self, request: ServiceRequest, now_ns: int) -> SequencedSdu:
        if isinstance(request, ServiceRequest):
            n = self._fragments._count(len(request.payload))
            if n > UINT64_MAX-self._last_tx_sequence:
                raise OverflowError("packet sequence space exhausted; establish a new session")
        mid, fragments = self._fragments._prepare_fragments(request, now_ns)
        first = self._last_tx_sequence+1
        endpoint = self._fragments._endpoint
        packets = tuple(
            SequencedFragment(first+i, fragment).to_packet(
                endpoint.local_address,endpoint.peer_address,request.stream_id,request.policy)
            for i,fragment in enumerate(fragments))
        self._fragments._message_id = mid
        self._last_tx_sequence += len(packets)
        return SequencedSdu(request.request_id,mid,first,self._last_tx_sequence,packets)

    def on_packet(self, packet: MacPacket, now_ns: int) -> SequencedReceive:
        before = self._fragments.snapshot(now_ns)
        if not before.active:
            return SequencedReceive(SequenceDisposition.CLOSED)
        try:
            envelope = SequencedFragment.from_packet(packet)
            self._fragments._validate_fragment(packet,envelope.fragment,packet.wire_size)
        except ValueError:
            self._invalid += 1
            return SequencedReceive(SequenceDisposition.INVALID)
        sequence = envelope.sequence
        disposition = self._window.classify(sequence, packet.packet_id)
        if not disposition.is_new:
            self._window.observe(sequence,packet.packet_id)
            return SequencedReceive(disposition,sequence)
        # The outer sequenced identity covers the complete fragment body and
        # addresses. Reconstructing a synthetic inner PDU would only validate
        # a hash we just generated; reuse the already validated fragment.
        message = self._fragments._accept_fragment(packet,envelope.fragment,now_ns)
        after = self._fragments.snapshot(now_ns)
        if after.capacity_rejections > before.capacity_rejections:
            # Allow the same sequence to be retried when capacity is freed.
            self._capacity_rejected += 1
            return SequencedReceive(SequenceDisposition.CAPACITY_REJECTED,sequence,
                                    reassembly_rejected=True)
        self._window.observe(sequence,packet.packet_id)
        # A new wire sequence that is suppressed by the fragment recent-ID
        # cache (or by a same-offset duplicate) was not admitted as new data.
        # Do not later treat it as an established positive acknowledgement.
        return SequencedReceive(disposition,sequence,message,
                                after.rejected_packets > before.rejected_packets
                                or after.duplicate_packets > before.duplicate_packets)

    def snapshot(self, now_ns: int) -> SequencingSnapshot:
        reassembly = self._fragments.snapshot(now_ns)
        return SequencingSnapshot(reassembly.active,self._last_tx_sequence,self._invalid,
                                  self._capacity_rejected,self._window.snapshot(),reassembly)
