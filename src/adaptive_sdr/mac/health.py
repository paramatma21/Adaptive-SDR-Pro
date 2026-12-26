"""Phase 9.4: session-bound, bidirectional MAC heartbeat monitoring.

The application serializes calls and transports returned control packets.
No threads, RF operations, automatic reconnect, or wall-clock dependency.
"""
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
import hashlib
import struct

from adaptive_sdr.mac.architecture import DeliveryPolicy, UINT64_MAX, _timestamp, _uint
from adaptive_sdr.mac.connection import ConnectionEndpoint, CONTROL_STREAM
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind, validate_unicast

_MAGIC = b"AHLT"
_VERSION = 1
_WIRE = struct.Struct("!4sBBH16sQ")
HEARTBEAT_BODY_BYTES = _WIRE.size
HEARTBEAT_PDU_BYTES = MAC_OVERHEAD_BYTES + HEARTBEAT_BODY_BYTES


class HeartbeatKind(IntEnum):
    PROBE = 1
    REPLY = 2


class HealthState(str, Enum):
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    LOST = "lost"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class HeartbeatMessage:
    kind: HeartbeatKind
    session_id: bytes
    sequence: int

    def __post_init__(self):
        if not isinstance(self.kind, HeartbeatKind):
            raise ValueError("invalid heartbeat kind")
        if not isinstance(self.session_id, bytes) or len(self.session_id) != 16:
            raise ValueError("expected 16-byte connection session ID")
        _uint(self.sequence, UINT64_MAX, "heartbeat sequence")
        if self.sequence == 0:
            raise ValueError("heartbeat sequence must be nonzero")

    def encode(self) -> bytes:
        return _WIRE.pack(_MAGIC, _VERSION, int(self.kind), 0, self.session_id, self.sequence)

    @classmethod
    def decode(cls, payload: bytes):
        if not isinstance(payload, bytes) or len(payload) != _WIRE.size:
            raise ValueError("invalid heartbeat body length")
        magic, version, kind, reserved, session, sequence = _WIRE.unpack(payload)
        if magic != _MAGIC or version != _VERSION or reserved:
            raise ValueError("unsupported heartbeat format")
        return cls(HeartbeatKind(kind), session, sequence)

    @staticmethod
    def _packet_id(source, destination, body):
        fields = struct.pack("!II", source, destination) + body
        return int.from_bytes(hashlib.sha256(b"ASDR-health-v1" + fields).digest()[:8], "big")

    def to_packet(self, source: int, destination: int) -> MacPacket:
        validate_unicast(source)
        validate_unicast(destination)
        body = self.encode()
        return MacPacket(source, destination, self._packet_id(source, destination, body),
                         CONTROL_STREAM, PacketKind.CONTROL, DeliveryPolicy.BEST_EFFORT, body)

    @classmethod
    def from_packet(cls, packet: MacPacket):
        if (not isinstance(packet, MacPacket) or packet.kind != PacketKind.CONTROL
                or packet.policy != DeliveryPolicy.BEST_EFFORT
                or packet.stream_id != CONTROL_STREAM or packet.broadcast):
            raise ValueError("not a unicast heartbeat control packet")
        message = cls.decode(packet.payload)
        if packet.packet_id != cls._packet_id(packet.source, packet.destination, packet.payload):
            raise ValueError("heartbeat packet ID mismatch")
        return message


@dataclass(frozen=True, slots=True)
class HealthConfig:
    probe_interval_ns: int = 1_000_000_000
    reply_timeout_ns: int = 500_000_000
    lost_after_misses: int = 3

    def __post_init__(self):
        if (type(self.probe_interval_ns) is not int or type(self.reply_timeout_ns) is not int
                or not 1 <= self.reply_timeout_ns <= self.probe_interval_ns):
            raise ValueError("require 0 < reply timeout <= probe interval")
        if type(self.lost_after_misses) is not int or not 1 <= self.lost_after_misses <= 256:
            raise ValueError("invalid consecutive miss threshold")


@dataclass(frozen=True, slots=True)
class HealthSnapshot:
    session_id: str
    state: HealthState
    observed_ns: int
    probes_sent: int
    replies_received: int
    probes_timed_out: int
    probes_cancelled: int
    consecutive_misses: int
    peer_probes_received: int
    ignored_packets: int
    pending_sequence: int | None
    last_reply_ns: int | None
    last_rtt_ns: int | None
    mean_rtt_ns: float | None

    @property
    def completed_probes(self) -> int:
        return self.replies_received + self.probes_timed_out

    @property
    def success_rate(self) -> float | None:
        return (self.replies_received / self.completed_probes
                if self.completed_probes else None)

    @property
    def reply_age_ns(self) -> int | None:
        return None if self.last_reply_ns is None else self.observed_ns - self.last_reply_ns


class ConnectionHealthMonitor:
    """One monitor per established local connection session.

    poll() issues at most one probe. on_packet() accepts an already
    CRC-checked and locally admitted control packet and may return a reply.
    Both peers independently probe and answer. Keep the same monitor for
    the lifetime of this session; create a new monitor only after handshake.
    A local reset closes the monitor on its next call.
    """

    def __init__(self, endpoint: ConnectionEndpoint, config: HealthConfig | None = None):
        if not isinstance(endpoint, ConnectionEndpoint) or endpoint.session is None:
            raise ValueError("health monitoring requires an established connection")
        if config is not None and not isinstance(config, HealthConfig):
            raise ValueError("expected heartbeat config")
        if endpoint.session.agreed_pdu_bytes < HEARTBEAT_PDU_BYTES:
            raise ValueError("negotiated PDU limit cannot carry heartbeat")
        self._endpoint = endpoint
        self._session = endpoint.session
        self._session_bytes = bytes.fromhex(self._session.session_id)
        self.config = config if config is not None else HealthConfig()
        self._last_time = endpoint._claim_health_monitor(self._session)
        self._next_probe_ns = None
        self._sequence = 0
        self._pending = None  # (sequence, generated_ns)
        self._last_peer_sequence = 0
        self._state = HealthState.UNKNOWN
        self._probes_sent = 0
        self._replies = 0
        self._timeouts = 0
        self._cancelled = 0
        self._misses = 0
        self._peer_probes = 0
        self._ignored = 0
        self._last_reply_ns = None
        self._last_rtt_ns = None
        self._total_rtt_ns = 0

    def _advance(self, now_ns):
        _timestamp(now_ns, "heartbeat clock")
        if self._last_time is not None and now_ns < self._last_time:
            raise ValueError("heartbeat clock moved backwards")
        self._last_time = now_ns
        if self._state == HealthState.CLOSED or self._endpoint.session is not self._session:
            self._state = HealthState.CLOSED
            if self._pending is not None:
                self._cancelled += 1
            self._pending = None
            return False
        if (self._pending is not None
                and now_ns - self._pending[1] >= self.config.reply_timeout_ns):
            self._pending = None
            self._timeouts += 1
            self._misses += 1
            self._state = (HealthState.LOST if self._misses >= self.config.lost_after_misses
                           else HealthState.DEGRADED)
        return True

    def poll(self, now_ns: int) -> MacPacket | None:
        if not self._advance(now_ns) or self._pending is not None:
            return None
        if self._next_probe_ns is not None and now_ns < self._next_probe_ns:
            return None
        if self._sequence == UINT64_MAX:
            raise OverflowError("heartbeat sequence exhausted; establish a new session")
        self._sequence += 1
        self._pending = (self._sequence, now_ns)
        self._next_probe_ns = now_ns + self.config.probe_interval_ns
        self._probes_sent += 1
        msg = HeartbeatMessage(HeartbeatKind.PROBE, self._session_bytes, self._sequence)
        return msg.to_packet(self._endpoint.local_address, self._endpoint.peer_address)

    def _ignore(self):
        self._ignored += 1
        return None

    def on_packet(self, packet: MacPacket, now_ns: int) -> MacPacket | None:
        if not self._advance(now_ns):
            return None
        if (not isinstance(packet, MacPacket) or packet.source != self._endpoint.peer_address
                or packet.destination != self._endpoint.local_address
                or packet.wire_size > self._session.agreed_pdu_bytes):
            return self._ignore()
        try:
            message = HeartbeatMessage.from_packet(packet)
        except ValueError:
            return self._ignore()
        if message.session_id != self._session_bytes:
            return self._ignore()
        if message.kind == HeartbeatKind.PROBE:
            if message.sequence <= self._last_peer_sequence:
                return self._ignore()
            self._last_peer_sequence = message.sequence
            self._peer_probes += 1
            return replace(message, kind=HeartbeatKind.REPLY).to_packet(
                self._endpoint.local_address, self._endpoint.peer_address)
        if self._pending is None or message.sequence != self._pending[0]:
            return self._ignore()
        self._last_rtt_ns = now_ns - self._pending[1]
        self._total_rtt_ns += self._last_rtt_ns
        self._last_reply_ns = now_ns
        self._pending = None
        self._replies += 1
        self._misses = 0
        self._state = HealthState.HEALTHY
        return None

    def snapshot(self, now_ns: int) -> HealthSnapshot:
        """Advance local deadlines and return immutable telemetry."""
        self._advance(now_ns)
        return HealthSnapshot(
            self._session.session_id, self._state, now_ns, self._probes_sent,
            self._replies, self._timeouts, self._cancelled, self._misses, self._peer_probes,
            self._ignored, None if self._pending is None else self._pending[0],
            self._last_reply_ns, self._last_rtt_ns,
            self._total_rtt_ns / self._replies if self._replies else None)
