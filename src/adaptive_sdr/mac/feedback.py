"""Phase 9.7 — session-scoped per-packet ACK/NACK feedback.

The caller transports immutable packets. There is no automatic retry,
retransmission timer, ARQ sliding window, or RF operation here.
"""
from dataclasses import dataclass
from enum import Enum, IntEnum
import hashlib
import struct

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, ServiceRequest, UINT64_MAX, _uint)
from adaptive_sdr.mac.connection import ConnectionEndpoint, CONTROL_STREAM
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind
from adaptive_sdr.mac.sequencing import (
    SequencedFragmentationEndpoint, SequencedReceive, SequencedSdu,
    SequenceDisposition, SequencingConfig, SequencingSnapshot)

_MAGIC = b"AFBK"
_VERSION = 1
_WIRE = struct.Struct("!4sBBBB16sQQ")
FEEDBACK_BODY_BYTES = _WIRE.size
FEEDBACK_PDU_BYTES = MAC_OVERHEAD_BYTES + FEEDBACK_BODY_BYTES


class FeedbackKind(IntEnum):
    ACK = 1
    NACK = 2


class FeedbackReason(IntEnum):
    NONE = 0
    MISSING = 1
    CAPACITY = 2
    REASSEMBLY = 3


@dataclass(frozen=True, slots=True)
class FeedbackMessage:
    kind: FeedbackKind
    reason: FeedbackReason
    session_id: bytes
    sequence: int
    data_packet_id: int

    def __post_init__(self):
        if not isinstance(self.kind, FeedbackKind) or not isinstance(self.reason, FeedbackReason):
            raise ValueError("invalid feedback kind/reason")
        if not isinstance(self.session_id, bytes) or len(self.session_id) != 16:
            raise ValueError("expected 16-byte session ID")
        _uint(self.sequence, UINT64_MAX, "feedback sequence")
        _uint(self.data_packet_id, UINT64_MAX, "data packet ID")
        if not self.sequence:
            raise ValueError("feedback sequence zero is reserved")
        if self.kind == FeedbackKind.ACK and self.reason != FeedbackReason.NONE:
            raise ValueError("ACK cannot have a rejection reason")
        if self.kind == FeedbackKind.NACK and self.reason == FeedbackReason.NONE:
            raise ValueError("NACK requires a rejection reason")
        if self.reason == FeedbackReason.MISSING and self.data_packet_id != 0:
            raise ValueError("missing packet fingerprint is unknown")

    def encode(self) -> bytes:
        return _WIRE.pack(_MAGIC,_VERSION,int(self.kind),int(self.reason),0,
                          self.session_id,self.sequence,self.data_packet_id)

    @classmethod
    def decode(cls, body: bytes):
        if not isinstance(body, bytes) or len(body) != _WIRE.size:
            raise ValueError("invalid feedback body length")
        magic,version,kind,reason,reserved,session,sequence,pid = _WIRE.unpack(body)
        if magic != _MAGIC or version != _VERSION or reserved:
            raise ValueError("unsupported feedback format")
        return cls(FeedbackKind(kind),FeedbackReason(reason),session,sequence,pid)

    @staticmethod
    def _packet_id(source,destination,body):
        fields = struct.pack("!II",source,destination)
        return int.from_bytes(hashlib.sha256(
            b"ASDR-feedback-v1"+fields+body).digest()[:8],"big")

    def to_packet(self,source: int,destination: int) -> MacPacket:
        body = self.encode()
        packet = MacPacket(source,destination,0,CONTROL_STREAM,PacketKind.CONTROL,
                           DeliveryPolicy.BEST_EFFORT,body)
        if packet.broadcast:
            raise ValueError("feedback must be unicast")
        return MacPacket(source,destination,self._packet_id(source,destination,body),
                         CONTROL_STREAM,PacketKind.CONTROL,DeliveryPolicy.BEST_EFFORT,body)

    @classmethod
    def from_packet(cls,packet: MacPacket):
        if (not isinstance(packet,MacPacket) or packet.kind != PacketKind.CONTROL
                or packet.policy != DeliveryPolicy.BEST_EFFORT
                or packet.stream_id != CONTROL_STREAM or packet.broadcast):
            raise ValueError("not a unicast feedback control packet")
        msg = cls.decode(packet.payload)
        if packet.packet_id != cls._packet_id(packet.source,packet.destination,packet.payload):
            raise ValueError("feedback packet ID mismatch")
        return msg


@dataclass(frozen=True, slots=True)
class FeedbackConfig:
    max_pending_packets: int = 4096
    max_gap_nacks: int = 8

    def __post_init__(self):
        if type(self.max_pending_packets) is not int or not 1 <= self.max_pending_packets <= 65536:
            raise ValueError("invalid pending feedback limit")
        if type(self.max_gap_nacks) is not int or not 0 <= self.max_gap_nacks <= 256:
            raise ValueError("invalid gap NACK limit")


@dataclass(frozen=True, slots=True)
class PendingFeedback:
    sequence: int
    packet_id: int
    request_id: int
    message_id: int


class FeedbackDisposition(str, Enum):
    ACKNOWLEDGED = "acknowledged"
    NEGATIVE = "negative"
    UNMATCHED = "unmatched"
    INVALID = "invalid"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    disposition: FeedbackDisposition
    message: FeedbackMessage | None = None
    pending: PendingFeedback | None = None


@dataclass(frozen=True, slots=True)
class FeedbackDataResult:
    received: SequencedReceive
    feedback: tuple[MacPacket,...]


@dataclass(frozen=True, slots=True)
class FeedbackSnapshot:
    active: bool
    pending: tuple[PendingFeedback,...]
    generated_acks: int
    generated_nacks: int
    received_acks: int
    received_nacks: int
    unmatched_feedback: int
    invalid_feedback: int
    abandoned_packets: int
    cancelled_packets: int
    sequencing: SequencingSnapshot


class FeedbackEndpoint:
    """Own the sole sequenced fragmentation path for one local session.

    ACKs describe admitted reliable packets, not complete SDU delivery.
    Positive feedback removes pending entries; negative feedback leaves
    them pending for the application (future ARQ) to resolve.
    """

    def __init__(self,endpoint: ConnectionEndpoint,
                 config: FeedbackConfig | None = None,
                 sequencing_config: SequencingConfig | None = None,
                 fragmentation_config: FragmentationConfig | None = None):
        if not isinstance(endpoint,ConnectionEndpoint) or endpoint.session is None:
            raise ValueError("feedback requires an established connection")
        if config is not None and not isinstance(config,FeedbackConfig):
            raise ValueError("expected feedback configuration")
        if sequencing_config is not None and not isinstance(sequencing_config,SequencingConfig):
            raise ValueError("expected sequencing configuration")
        self.config = config if config is not None else FeedbackConfig()
        seq_config = sequencing_config if sequencing_config is not None else SequencingConfig()
        self._endpoint = endpoint
        self._session = endpoint.session
        self._session_bytes = bytes.fromhex(self._session.session_id)
        self._data = SequencedFragmentationEndpoint(endpoint,seq_config,fragmentation_config)
        self._size = seq_config.observation_window
        self._history: list[tuple[int,FeedbackReason] | None] = [None]*self._size
        self._pending: dict[int,PendingFeedback] = {}
        self._generated_acks = self._generated_nacks = 0
        self._received_acks = self._received_nacks = 0
        self._unmatched = self._invalid = self._abandoned = self._cancelled = 0

    @property
    def fragment_payload_bytes(self):
        return self._data.fragment_payload_bytes

    def _advance(self,now_ns):
        snapshot = self._data.snapshot(now_ns)
        if not snapshot.active:
            self._cancelled += len(self._pending)
            self._pending.clear()
        return snapshot

    def fragment(self,request: ServiceRequest,now_ns: int) -> SequencedSdu:
        if not self._advance(now_ns).active:
            raise ValueError("feedback session closed")
        self._endpoint.limits.check_request(request)
        if request.policy == DeliveryPolicy.RELIABLE:
            cap = self.fragment_payload_bytes
            count = (len(request.payload)+cap-1)//cap
            if count > self.config.max_pending_packets-len(self._pending):
                raise BufferError("pending feedback capacity exceeded")
        batch = self._prepare(request,now_ns)
        if request.policy == DeliveryPolicy.RELIABLE:
            for i,packet in enumerate(batch.packets,batch.first_sequence):
                self._register(i,packet,batch.request_id,batch.message_id)
        return batch

    def _prepare(self,request: ServiceRequest,now_ns: int) -> SequencedSdu:
        """Internal generation only; sliding-window releases register later."""
        return self._data.fragment(request,now_ns)

    def _register(self,sequence,packet,request_id,message_id):
        """Register one newly released reliable packet (serialized caller)."""
        if packet.policy != DeliveryPolicy.RELIABLE or sequence in self._pending:
            raise ValueError("invalid or duplicate pending registration")
        if len(self._pending) >= self.config.max_pending_packets:
            raise BufferError("pending feedback capacity exceeded")
        self._pending[sequence] = PendingFeedback(sequence,packet.packet_id,request_id,message_id)

    def _emit(self,reason,sequence,pid):
        kind = FeedbackKind.ACK if reason == FeedbackReason.NONE else FeedbackKind.NACK
        if kind == FeedbackKind.ACK:
            self._generated_acks += 1
        else:
            self._generated_nacks += 1
        return FeedbackMessage(kind,reason,self._session_bytes,sequence,pid).to_packet(
            self._endpoint.local_address,self._endpoint.peer_address)

    def on_data(self,packet: MacPacket,now_ns: int) -> FeedbackDataResult:
        before = self._advance(now_ns)
        result = self._data.on_packet(packet,now_ns)
        seq = result.sequence
        status = result.disposition
        replies = []
        if status.is_new:
            if packet.policy == DeliveryPolicy.RELIABLE:
                reason = (FeedbackReason.REASSEMBLY if result.reassembly_rejected
                          else FeedbackReason.NONE)
                self._history[seq % self._size] = (seq,reason)
                replies.append(self._emit(reason,seq,packet.packet_id))
            if status == SequenceDisposition.GAP:
                # Report only newly exposed retained gaps, bounded per event.
                # The missing packet's delivery policy and fingerprint are unknown.
                start = max(before.window.highest_seen+1,seq-self._size+1,1)
                end = min(seq,start+self.config.max_gap_nacks)
                replies.extend(self._emit(FeedbackReason.MISSING,i,0)
                               for i in range(start,end))
        elif status == SequenceDisposition.DUPLICATE and packet.policy == DeliveryPolicy.RELIABLE:
            history = self._history[seq % self._size]
            if history is not None and history[0] == seq:
                replies.append(self._emit(history[1],seq,packet.packet_id))
        elif (status == SequenceDisposition.CAPACITY_REJECTED
              and packet.policy == DeliveryPolicy.RELIABLE):
            replies.append(self._emit(FeedbackReason.CAPACITY,seq,packet.packet_id))
        return FeedbackDataResult(result,tuple(replies))

    def on_feedback(self,packet: MacPacket,now_ns: int) -> FeedbackEvent:
        if not self._advance(now_ns).active:
            return FeedbackEvent(FeedbackDisposition.CLOSED)
        try:
            if (not isinstance(packet,MacPacket) or packet.source != self._endpoint.peer_address
                    or packet.destination != self._endpoint.local_address
                    or packet.wire_size > self._session.agreed_pdu_bytes):
                raise ValueError("invalid feedback address or size")
            msg = FeedbackMessage.from_packet(packet)
            if msg.session_id != self._session_bytes:
                raise ValueError("feedback session mismatch")
        except ValueError:
            self._invalid += 1
            return FeedbackEvent(FeedbackDisposition.INVALID)
        pending = self._pending.get(msg.sequence)
        if pending is None:
            self._unmatched += 1
            return FeedbackEvent(FeedbackDisposition.UNMATCHED,msg)
        if msg.reason != FeedbackReason.MISSING and msg.data_packet_id != pending.packet_id:
            self._invalid += 1
            return FeedbackEvent(FeedbackDisposition.INVALID,msg)
        if msg.kind == FeedbackKind.ACK:
            pending = self._acknowledge_registered(msg.sequence,pending.packet_id)
            return FeedbackEvent(FeedbackDisposition.ACKNOWLEDGED,msg,pending)
        self._received_nacks += 1
        return FeedbackEvent(FeedbackDisposition.NEGATIVE,msg,pending)

    def _acknowledge_registered(self,sequence,packet_id):
        """Resolve an already validated acknowledgement, single or bitmap."""
        pending = self._pending.get(sequence)
        if pending is None or pending.packet_id != packet_id:
            raise ValueError("ACK does not match a pending packet")
        self._received_acks += 1
        del self._pending[sequence]
        return pending

    def abandon(self,sequence: int,now_ns: int) -> PendingFeedback | None:
        """Explicitly release a pending entry without claiming delivery."""
        _uint(sequence,UINT64_MAX,"pending sequence")
        if not sequence:
            raise ValueError("sequence zero is reserved")
        if not self._advance(now_ns).active:
            return None
        pending = self._pending.pop(sequence,None)
        if pending is not None:
            self._abandoned += 1
        return pending

    def snapshot(self,now_ns: int) -> FeedbackSnapshot:
        seq = self._advance(now_ns)
        return FeedbackSnapshot(
            seq.active,tuple(self._pending.values()),self._generated_acks,
            self._generated_nacks,self._received_acks,self._received_nacks,
            self._unmatched,self._invalid,self._abandoned,self._cancelled,seq)
