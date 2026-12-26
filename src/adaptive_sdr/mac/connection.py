"""Phase 9.3: bounded point-to-point MAC connection establishment.

The caller drives local monotonic time and transports generated control
packets. No radio, wall-clock sleeps, peer authentication or data ARQ.
"""
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
import hashlib
import secrets
import struct
from typing import Callable

from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, UINT64_MAX, _timestamp, _uint
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind, validate_unicast
from adaptive_sdr.phy.advanced_frame import MAX_PAYLOAD

_MAGIC = b"ACON"
_VERSION = 1
_WIRE = struct.Struct("!4sBBHQQII")
_SESSION = struct.Struct("!IIQQII")
HANDSHAKE_BODY_BYTES = _WIRE.size
HANDSHAKE_PDU_BYTES = MAC_OVERHEAD_BYTES + HANDSHAKE_BODY_BYTES
CONTROL_STREAM = 0


class HandshakeKind(IntEnum):
    REQUEST = 1
    RESPONSE = 2
    CONFIRM = 3
    READY = 4


class ConnectionRole(str, Enum):
    INITIATOR = "initiator"
    RESPONDER = "responder"


class ConnectionState(str, Enum):
    IDLE = "idle"
    LISTEN = "listen"
    WAIT_RESPONSE = "wait_response"
    WAIT_CONFIRM = "wait_confirm"
    WAIT_READY = "wait_ready"
    ESTABLISHED = "established"
    FAILED = "failed"


def _mtu(value):
    if type(value) is not int or not HANDSHAKE_PDU_BYTES <= value <= MAX_PAYLOAD:
        raise ValueError("invalid connection PDU limit")


def _positive_nonce(value):
    _uint(value, UINT64_MAX, "connection nonce")
    if value == 0:
        raise ValueError("zero connection nonce")


@dataclass(frozen=True, slots=True)
class HandshakeMessage:
    kind: HandshakeKind
    initiator_nonce: int
    responder_nonce: int
    offered_pdu_bytes: int
    agreed_pdu_bytes: int

    def __post_init__(self):
        if not isinstance(self.kind, HandshakeKind):
            raise ValueError("invalid handshake kind")
        _positive_nonce(self.initiator_nonce)
        _mtu(self.offered_pdu_bytes)
        if self.kind == HandshakeKind.REQUEST:
            if (type(self.responder_nonce) is not int or type(self.agreed_pdu_bytes) is not int
                    or self.responder_nonce != 0 or self.agreed_pdu_bytes != 0):
                raise ValueError("request cannot contain responder parameters")
        else:
            _positive_nonce(self.responder_nonce)
            _mtu(self.agreed_pdu_bytes)
            if self.agreed_pdu_bytes > self.offered_pdu_bytes:
                raise ValueError("negotiated PDU limit exceeds offer")

    def encode(self) -> bytes:
        return _WIRE.pack(_MAGIC, _VERSION, int(self.kind), 0,
                          self.initiator_nonce, self.responder_nonce,
                          self.offered_pdu_bytes, self.agreed_pdu_bytes)

    @classmethod
    def decode(cls, payload: bytes):
        if not isinstance(payload, bytes) or len(payload) != _WIRE.size:
            raise ValueError("invalid handshake body length")
        magic, version, kind, reserved, initiator, responder, offered, agreed = _WIRE.unpack(payload)
        if magic != _MAGIC or version != _VERSION or reserved != 0:
            raise ValueError("unsupported handshake format")
        return cls(HandshakeKind(kind), initiator, responder, offered, agreed)

    @staticmethod
    def _packet_id(source, destination, body):
        raw = b"ASDR-connect-v1" + struct.pack("!II", source, destination) + body
        return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")

    def to_packet(self, source: int, destination: int) -> MacPacket:
        validate_unicast(source)
        validate_unicast(destination)
        body = self.encode()
        return MacPacket(source, destination, self._packet_id(source, destination, body),
                         CONTROL_STREAM, PacketKind.CONTROL, DeliveryPolicy.BEST_EFFORT, body)

    @classmethod
    def from_packet(cls, packet: MacPacket):
        if (not isinstance(packet, MacPacket) or packet.kind != PacketKind.CONTROL
                or packet.policy != DeliveryPolicy.BEST_EFFORT or packet.stream_id != CONTROL_STREAM
                or packet.broadcast):
            raise ValueError("not a unicast handshake control packet")
        message = cls.decode(packet.payload)
        if packet.packet_id != cls._packet_id(packet.source, packet.destination, packet.payload):
            raise ValueError("handshake packet ID mismatch")
        return message


@dataclass(frozen=True, slots=True)
class ConnectionSession:
    initiator_address: int
    responder_address: int
    initiator_nonce: int
    responder_nonce: int
    offered_pdu_bytes: int
    agreed_pdu_bytes: int

    def __post_init__(self):
        validate_unicast(self.initiator_address)
        validate_unicast(self.responder_address)
        if self.initiator_address == self.responder_address:
            raise ValueError("connection endpoints must differ")
        HandshakeMessage(HandshakeKind.RESPONSE, self.initiator_nonce,
                         self.responder_nonce, self.offered_pdu_bytes, self.agreed_pdu_bytes)

    @property
    def session_id(self) -> str:
        fields = _SESSION.pack(self.initiator_address, self.responder_address,
                               self.initiator_nonce, self.responder_nonce,
                               self.offered_pdu_bytes, self.agreed_pdu_bytes)
        return hashlib.sha256(b"ASDR-session-v1"+fields).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class ConnectionConfig:
    retry_timeout_ns: int = 250_000_000
    max_attempts: int = 5

    def __post_init__(self):
        if type(self.retry_timeout_ns) is not int or self.retry_timeout_ns < 1:
            raise ValueError("invalid handshake retry timeout")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 256:
            raise ValueError("invalid handshake attempt limit")


class ConnectionEndpoint:
    """One explicitly assigned peer and role, one session at a time.

    start/on_packet/poll return at most one outbound MAC packet; the
    caller transports it and advances local monotonic time. Retry
    accounting starts when a packet is generated, not at actual RF TX.
    """

    def __init__(self, local_address: int, peer_address: int, role: ConnectionRole,
                 limits: MacLimits | None = None, config: ConnectionConfig | None = None,
                 nonce_factory: Callable[[], int] | None = None):
        validate_unicast(local_address)
        validate_unicast(peer_address)
        if local_address == peer_address or not isinstance(role, ConnectionRole):
            raise ValueError("invalid peer or connection role")
        if limits is not None and not isinstance(limits, MacLimits):
            raise ValueError("expected MAC limits")
        if config is not None and not isinstance(config, ConnectionConfig):
            raise ValueError("expected connection config")
        if nonce_factory is not None and not callable(nonce_factory):
            raise ValueError("expected nonce factory")
        self.local_address, self.peer_address, self.role = local_address, peer_address, role
        self.limits = limits if limits is not None else MacLimits()
        _mtu(self.limits.max_pdu_bytes)
        self.config = config if config is not None else ConnectionConfig()
        self._nonce_factory = nonce_factory if nonce_factory is not None else lambda: secrets.randbelow(UINT64_MAX)+1
        self._last_nonce = None
        self._last_time = None
        self._reset()

    def _reset(self):
        self.state = (ConnectionState.IDLE if self.role == ConnectionRole.INITIATOR
                      else ConnectionState.LISTEN)
        self._request = None
        self._transcript = None
        self._session = None
        self._health_monitor_claimed = False
        self._fragmentation_claimed = False
        self._pending = None
        self._deadline = None
        self._attempts = 0
        self._ready_deadline = None
        self._ready_attempts = 0
        self.failure_reason = None
        self._sent = Counter()
        self._ignored = 0

    @property
    def session(self) -> ConnectionSession | None:
        return self._session if self.state == ConnectionState.ESTABLISHED else None

    def _claim_health_monitor(self, session: ConnectionSession) -> int:
        """Reserve one heartbeat sequence space for this local session."""
        if self.session is not session or self._health_monitor_claimed:
            raise ValueError("session already has a health monitor or is no longer established")
        self._health_monitor_claimed = True
        return self._last_time

    def _claim_fragmentation(self, session: ConnectionSession) -> int:
        """Reserve one data-message ID space for this local session."""
        if self.session is not session or self._fragmentation_claimed:
            raise ValueError("session already has fragmentation or is no longer established")
        self._fragmentation_claimed = True
        return self._last_time

    @property
    def sent_counts(self) -> dict[str, int]:
        return dict(self._sent)

    @property
    def ignored_packets(self) -> int:
        return self._ignored

    def _time(self, now_ns):
        _timestamp(now_ns, "connection clock")
        if self._last_time is not None and now_ns < self._last_time:
            raise ValueError("connection clock moved backwards")
        self._last_time = now_ns

    def _nonce(self):
        nonce = self._nonce_factory()
        _positive_nonce(nonce)
        if nonce == self._last_nonce:
            raise ValueError("connection nonce repeated")
        self._last_nonce = nonce
        return nonce

    def _emit(self, message):
        self._sent[message.kind.name] += 1
        return message.to_packet(self.local_address, self.peer_address)

    def _begin(self, message, state, now):
        self.state = state
        self._pending = message
        self._attempts = 1
        self._deadline = now+self.config.retry_timeout_ns
        return self._emit(message)

    def _clear_pending(self):
        self._pending = None
        self._deadline = None
        self._attempts = 0

    def _expire(self, now):
        if (self._pending is not None and self._attempts >= self.config.max_attempts
                and now >= self._deadline):
            self.failure_reason = f"{self.state.value} retry budget exhausted"
            self.state = ConnectionState.FAILED
            self._clear_pending()
            return True
        return False

    def _retry(self, now):
        if self._expire(now) or self._pending is None or now < self._deadline:
            return None
        self._attempts += 1
        self._deadline = now+self.config.retry_timeout_ns
        return self._emit(self._pending)

    def _establish(self):
        t = self._transcript
        initiator, responder = ((self.local_address, self.peer_address)
                                if self.role == ConnectionRole.INITIATOR
                                else (self.peer_address, self.local_address))
        self._session = ConnectionSession(initiator, responder, t.initiator_nonce,
                                          t.responder_nonce, t.offered_pdu_bytes, t.agreed_pdu_bytes)
        self._clear_pending()
        self.state = ConnectionState.ESTABLISHED

    def start(self, now_ns: int) -> MacPacket:
        self._time(now_ns)
        if self.role != ConnectionRole.INITIATOR or self.state != ConnectionState.IDLE:
            raise ValueError("only an idle initiator may start")
        self._request = HandshakeMessage(HandshakeKind.REQUEST, self._nonce(), 0,
                                         self.limits.max_pdu_bytes, 0)
        return self._begin(self._request, ConnectionState.WAIT_RESPONSE, now_ns)

    def reset(self, now_ns: int) -> None:
        """Local reset only; does not disconnect the remote endpoint."""
        self._time(now_ns)
        self._reset()

    def poll(self, now_ns: int) -> MacPacket | None:
        self._time(now_ns)
        return self._retry(now_ns)

    def _same_transcript(self, message, kind):
        return self._transcript is not None and message == replace(self._transcript, kind=kind)

    def _ready(self, now):
        # Only the matching CONFIRM can trigger READY, even after establishment.
        # Pace and bound duplicate responses rather than reopening the session.
        if self._ready_attempts >= self.config.max_attempts:
            return None
        if self._ready_deadline is not None and now < self._ready_deadline:
            return None
        self._ready_attempts += 1
        self._ready_deadline = now+self.config.retry_timeout_ns
        return self._emit(replace(self._transcript, kind=HandshakeKind.READY))

    def _ignore(self):
        self._ignored += 1
        return None

    def on_packet(self, packet: MacPacket, now_ns: int) -> MacPacket | None:
        """Process an already CRC-validated, locally admitted MAC packet."""
        self._time(now_ns)
        if self._expire(now_ns) or self.state == ConnectionState.FAILED:
            return self._ignore()
        if (not isinstance(packet, MacPacket) or packet.source != self.peer_address
                or packet.destination != self.local_address or packet.wire_size > self.limits.max_pdu_bytes):
            return self._ignore()
        try:
            message = HandshakeMessage.from_packet(packet)
        except ValueError:
            return self._ignore()

        if self.role == ConnectionRole.INITIATOR:
            if self.state == ConnectionState.WAIT_RESPONSE and message.kind == HandshakeKind.RESPONSE:
                if (message.initiator_nonce != self._request.initiator_nonce
                        or message.offered_pdu_bytes != self._request.offered_pdu_bytes):
                    return self._ignore()
                self._transcript = message
                return self._begin(replace(message, kind=HandshakeKind.CONFIRM),
                                   ConnectionState.WAIT_READY, now_ns)
            if self.state == ConnectionState.WAIT_READY:
                if self._same_transcript(message, HandshakeKind.READY):
                    self._establish()
                    return None
                if self._same_transcript(message, HandshakeKind.RESPONSE):
                    return self._retry(now_ns)
            return self._ignore()

        # Responder only allocates session parameters for the configured peer.
        if self.state == ConnectionState.LISTEN and message.kind == HandshakeKind.REQUEST:
            self._request = message
            agreed = min(message.offered_pdu_bytes, self.limits.max_pdu_bytes)
            self._transcript = HandshakeMessage(HandshakeKind.RESPONSE,
                                                message.initiator_nonce, self._nonce(),
                                                message.offered_pdu_bytes, agreed)
            return self._begin(self._transcript, ConnectionState.WAIT_CONFIRM, now_ns)
        if self.state == ConnectionState.WAIT_CONFIRM:
            if self._same_transcript(message, HandshakeKind.CONFIRM):
                self._establish()
                return self._ready(now_ns)
            if message == self._request:
                return self._retry(now_ns)
        if (self.state == ConnectionState.ESTABLISHED
                and self._same_transcript(message, HandshakeKind.CONFIRM)):
            return self._ready(now_ns)
        return self._ignore()
