"""Phase 9.8 — bounded selective-repeat ARQ over Phase 9.7 feedback.

The caller drives monotonic time and transports all generated packets.
No radio, worker thread, queued sliding window or adaptive timeout here.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, ServiceRequest, UINT64_MAX, _uint)
from adaptive_sdr.mac.connection import ConnectionEndpoint
from adaptive_sdr.mac.feedback import (
    FeedbackConfig, FeedbackDataResult, FeedbackDisposition, FeedbackEndpoint,
    FeedbackEvent, FeedbackReason, FeedbackSnapshot)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.packet import MacPacket
from adaptive_sdr.mac.sequencing import (
    SEQUENCED_OVERHEAD_BYTES, SequencingConfig, SequencedSdu)


@dataclass(frozen=True, slots=True)
class ArqConfig:
    retry_timeout_ns: int = 250_000_000
    max_attempts: int = 5
    nack_retry_spacing_ns: int = 20_000_000
    max_pending_bytes: int = 8 * 1024 * 1024
    recent_outcome_limit: int = 256

    def __post_init__(self):
        if (type(self.retry_timeout_ns) is not int or type(self.nack_retry_spacing_ns) is not int
                or not 1 <= self.nack_retry_spacing_ns <= self.retry_timeout_ns):
            raise ValueError("require 0 < NACK retry spacing <= retry timeout")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 256:
            raise ValueError("invalid ARQ attempt limit")
        if type(self.max_pending_bytes) is not int or self.max_pending_bytes < 1:
            raise ValueError("invalid ARQ byte reservation limit")
        if type(self.recent_outcome_limit) is not int or not 1 <= self.recent_outcome_limit <= 65536:
            raise ValueError("invalid ARQ outcome history limit")


class ArqMessageState(str, Enum):
    PACKETS_ACKNOWLEDGED = "packets_acknowledged"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ArqFailureReason(str, Enum):
    NONE = ""
    RETRY_EXHAUSTED = "retry_exhausted"
    REASSEMBLY_REJECTED = "reassembly_rejected"
    SESSION_CLOSED = "session_closed"
    APPLICATION_CANCELLED = "application_cancelled"


@dataclass(frozen=True, slots=True)
class ArqOutcome:
    message_id: int
    request_id: int
    state: ArqMessageState
    reason: ArqFailureReason
    acknowledged_packets: int
    total_packets: int
    failed_sequence: int | None
    observed_ns: int


@dataclass(frozen=True, slots=True)
class ArqPacketStatus:
    sequence: int
    message_id: int
    request_id: int
    attempts: int
    last_generated_ns: int
    next_deadline_ns: int
    packet_id: int
    rto_ns: int = 0
    timeout_deadline_ns: int = 0


@dataclass(frozen=True, slots=True)
class ArqUpdate:
    retransmissions: tuple[MacPacket,...] = ()
    outcomes: tuple[ArqOutcome,...] = ()


@dataclass(frozen=True, slots=True)
class ArqFeedbackResult:
    event: FeedbackEvent
    update: ArqUpdate


@dataclass(frozen=True, slots=True)
class ArqDataResult:
    data: FeedbackDataResult
    outcomes: tuple[ArqOutcome,...] = ()


@dataclass(frozen=True, slots=True)
class ArqSnapshot:
    active: bool
    pending_bytes: int
    pending_packets: tuple[ArqPacketStatus,...]
    active_messages: int
    initial_packets_generated: int
    retransmissions_generated: int
    acknowledged_packets: int
    acknowledged_messages: int
    failed_messages: int
    cancelled_messages: int
    recent_outcomes: tuple[ArqOutcome,...]
    feedback: FeedbackSnapshot


@dataclass(slots=True)
class _Pending:
    packet: MacPacket
    message_id: int
    request_id: int
    attempts: int
    last_generated_ns: int
    deadline_ns: int
    rto_ns: int
    timeout_deadline_ns: int


@dataclass(slots=True)
class _Message:
    request_id: int
    total_packets: int
    outstanding: set[int]
    acknowledged: int = 0


class SelectiveRepeatEndpoint:
    """One data/feedback/ARQ owner for an established local connection.

    submit() generates the initial complete batch and reserves reliable
    packets. poll() and on_feedback() produce retransmissions automatically
    (caller transports them). No retry is generated for acknowledged packets.
    """

    def __init__(self,endpoint: ConnectionEndpoint,config: ArqConfig | None = None,
                 feedback_config: FeedbackConfig | None = None,
                 sequencing_config: SequencingConfig | None = None,
                 fragmentation_config: FragmentationConfig | None = None):
        if not isinstance(endpoint,ConnectionEndpoint) or endpoint.session is None:
            raise ValueError("ARQ requires an established connection")
        if config is not None and not isinstance(config,ArqConfig):
            raise ValueError("expected ARQ configuration")
        if sequencing_config is not None and not isinstance(sequencing_config,SequencingConfig):
            raise ValueError("expected sequencing configuration")
        self.config = config if config is not None else ArqConfig()
        seq_config = sequencing_config if sequencing_config is not None else SequencingConfig()
        self._window = seq_config.observation_window
        self._endpoint = endpoint
        self._feedback = FeedbackEndpoint(endpoint,feedback_config,seq_config,fragmentation_config)
        self._pending: dict[int,_Pending] = {}
        self._messages: dict[int,_Message] = {}
        self._history = deque(maxlen=self.config.recent_outcome_limit)
        self._pending_bytes = 0
        self._initial = self._retransmissions = self._acknowledged = 0
        self._completed = self._failed = self._cancelled = 0

    @property
    def fragment_payload_bytes(self):
        return self._feedback.fragment_payload_bytes

    def _remove_packet(self,sequence):
        p = self._pending.pop(sequence)
        self._pending_bytes -= p.packet.wire_size
        return p

    def _finish(self,mid,state,reason,now_ns,failed_sequence=None,closed=False):
        record = self._messages.pop(mid)
        for seq in sorted(record.outstanding):
            self._remove_packet(seq)
            if not closed:
                self._feedback.abandon(seq,now_ns)
        if state == ArqMessageState.PACKETS_ACKNOWLEDGED:
            self._completed += 1
        elif state == ArqMessageState.FAILED:
            self._failed += 1
        else:
            self._cancelled += 1
        outcome = ArqOutcome(mid,record.request_id,state,reason,record.acknowledged,
                             record.total_packets,failed_sequence,now_ns)
        self._history.append(outcome)
        return outcome

    def _advance(self,now_ns):
        feedback = self._feedback.snapshot(now_ns)
        outcomes = ()
        if not feedback.active:
            outcomes = tuple(self._finish(mid,ArqMessageState.CANCELLED,
                                          ArqFailureReason.SESSION_CLOSED,now_ns,closed=True)
                             for mid in tuple(self._messages))
        return feedback,outcomes

    def submit(self,request: ServiceRequest,now_ns: int) -> SequencedSdu:
        feedback,_ = self._advance(now_ns)
        if not feedback.active:
            raise ValueError("ARQ session closed")
        self._endpoint.limits.check_request(request)
        cap = self.fragment_payload_bytes
        count = (len(request.payload)+cap-1)//cap
        reliable = request.policy == DeliveryPolicy.RELIABLE
        last = feedback.sequencing.last_generated_sequence+count
        # Prevent a live reliable sequence from aging out in a same-sized
        # peer observation history. This is a whole-batch admission guard,
        # not the queued sliding-window scheduler in the next milestone.
        if self._pending:
            oldest = min(self._pending)
        elif reliable:
            oldest = feedback.sequencing.last_generated_sequence+1
        else:
            oldest = None
        if oldest is not None and last-oldest+1 > self._window:
            raise BufferError("batch exceeds safe outstanding sequence span")
        if reliable and self._pending_bytes+len(request.payload)+count*SEQUENCED_OVERHEAD_BYTES > self.config.max_pending_bytes:
            raise BufferError("ARQ pending byte capacity exceeded")
        batch = self._feedback.fragment(request,now_ns)
        self._initial += len(batch.packets)
        if reliable:
            outstanding = set(range(batch.first_sequence,batch.last_sequence+1))
            self._messages[batch.message_id] = _Message(batch.request_id,len(batch.packets),outstanding)
            for sequence,packet in enumerate(batch.packets,batch.first_sequence):
                self._pending[sequence] = self._new_pending(packet,batch.message_id,
                                                            batch.request_id,now_ns)
                self._pending_bytes += packet.wire_size
        return batch

    def _initial_rto(self):
        return self.config.retry_timeout_ns

    def _retry_rto(self,pending,timeout_driven):
        return self.config.retry_timeout_ns

    def _new_pending(self,packet,message_id,request_id,now_ns):
        rto = self._initial_rto()
        return _Pending(packet,message_id,request_id,1,now_ns,now_ns+rto,rto,now_ns+rto)

    def _retry(self,pending,now_ns):
        # Keep the natural timeout separate from a NACK-accelerated deadline.
        # A paced gap repair before natural expiry is not a timeout sample.
        rto = self._retry_rto(pending,now_ns >= pending.timeout_deadline_ns)
        pending.attempts += 1
        pending.last_generated_ns = now_ns
        pending.rto_ns = rto
        pending.deadline_ns = pending.timeout_deadline_ns = now_ns+rto
        self._retransmissions += 1
        return pending.packet

    def poll(self,now_ns: int) -> ArqUpdate:
        feedback,outcomes = self._advance(now_ns)
        if not feedback.active:
            return ArqUpdate(outcomes=outcomes)
        # Resolve exhausted messages first. Never emit another sibling
        # packet from a message that failed during this same poll.
        failed = {}
        for sequence,p in self._pending.items():
            if now_ns >= p.deadline_ns and p.attempts >= self.config.max_attempts:
                failed.setdefault(p.message_id,sequence)
        ended = tuple(self._finish(mid,ArqMessageState.FAILED,
                                   ArqFailureReason.RETRY_EXHAUSTED,now_ns,sequence)
                      for mid,sequence in failed.items())
        retry = tuple(self._retry(p,now_ns) for p in self._pending.values()
                      if now_ns >= p.deadline_ns)
        return ArqUpdate(retry,outcomes+ended)

    def on_feedback(self,packet: MacPacket,now_ns: int) -> ArqFeedbackResult:
        _,outcomes = self._advance(now_ns)
        event = self._feedback.on_feedback(packet,now_ns)
        return self._apply_feedback_event(event,now_ns,outcomes)

    def _apply_feedback_event(self,event,now_ns,outcomes=()):
        """Process a validated logical per-packet event (including bitmap ACKs)."""
        retransmissions = ()
        if event.disposition == FeedbackDisposition.ACKNOWLEDGED:
            seq = event.pending.sequence
            p = self._remove_packet(seq)
            message = self._messages[p.message_id]
            message.outstanding.remove(seq)
            message.acknowledged += 1
            self._acknowledged += 1
            if not message.outstanding:
                outcomes += (self._finish(p.message_id,ArqMessageState.PACKETS_ACKNOWLEDGED,
                                          ArqFailureReason.NONE,now_ns),)
        elif event.disposition == FeedbackDisposition.NEGATIVE:
            seq = event.pending.sequence
            p = self._pending[seq]
            if event.message.reason == FeedbackReason.REASSEMBLY:
                outcomes += (self._finish(p.message_id,ArqMessageState.FAILED,
                                          ArqFailureReason.REASSEMBLY_REJECTED,now_ns,seq),)
            elif event.message.reason == FeedbackReason.MISSING and p.attempts < self.config.max_attempts:
                # A repeated or delayed gap report cannot exhaust retries
                # at one instant. CAPACITY NACKs instead wait for normal RTO.
                earliest = max(now_ns,p.last_generated_ns+self.config.nack_retry_spacing_ns)
                p.deadline_ns = min(p.deadline_ns,earliest)
                if now_ns >= p.deadline_ns:
                    retransmissions = (self._retry(p,now_ns),)
            # A final-attempt NACK may refer to an earlier transmission.
            # Allow the last attempt its full timeout for a possible ACK.
        return ArqFeedbackResult(event,ArqUpdate(retransmissions,outcomes))

    def on_data(self,packet: MacPacket,now_ns: int) -> ArqDataResult:
        _,outcomes = self._advance(now_ns)
        return ArqDataResult(self._feedback.on_data(packet,now_ns),outcomes)

    def cancel(self,message_id: int,now_ns: int) -> ArqUpdate:
        """Release all unresolved packets of a local message, not delivery."""
        _uint(message_id,UINT64_MAX,"message ID")
        if not message_id:
            raise ValueError("message ID zero is reserved")
        feedback,outcomes = self._advance(now_ns)
        if feedback.active and message_id in self._messages:
            outcomes += (self._finish(message_id,ArqMessageState.CANCELLED,
                                      ArqFailureReason.APPLICATION_CANCELLED,now_ns),)
        return ArqUpdate(outcomes=outcomes)

    def snapshot(self,now_ns: int) -> ArqSnapshot:
        feedback,_ = self._advance(now_ns)
        statuses = tuple(ArqPacketStatus(seq,p.message_id,p.request_id,p.attempts,
                                         p.last_generated_ns,p.deadline_ns,p.packet.packet_id,
                                         p.rto_ns,p.timeout_deadline_ns)
                         for seq,p in self._pending.items())
        return ArqSnapshot(feedback.active,self._pending_bytes,statuses,len(self._messages),
                           self._initial,self._retransmissions,self._acknowledged,
                           self._completed,self._failed,self._cancelled,
                           tuple(self._history),feedback)
