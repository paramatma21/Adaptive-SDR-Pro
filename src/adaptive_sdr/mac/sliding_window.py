"""Phase 9.9 — queued sliding-window selective-repeat transmission.

Uses the existing Phase 9.8 retry engine and unchanged wire formats.
Applications transport only released packets, not all prepared fragments.
"""
from collections import OrderedDict
from dataclasses import dataclass

from adaptive_sdr.mac.architecture import DeliveryPolicy, ServiceRequest
from adaptive_sdr.mac.arq import (
    ArqConfig, ArqOutcome, ArqSnapshot, SelectiveRepeatEndpoint, _Message, _Pending)
from adaptive_sdr.mac.connection import ConnectionEndpoint
from adaptive_sdr.mac.feedback import (
    FeedbackConfig, FeedbackDisposition, FeedbackEvent)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.packet import MacPacket
from adaptive_sdr.mac.sequencing import SEQUENCED_OVERHEAD_BYTES, SequencingConfig


@dataclass(frozen=True, slots=True)
class SlidingWindowConfig:
    window_packets: int = 64
    max_queued_packets: int = 8192
    max_queued_bytes: int = 8 * 1024 * 1024

    def __post_init__(self):
        if type(self.window_packets) is not int or not 1 <= self.window_packets <= 65536:
            raise ValueError("invalid send window size")
        if type(self.max_queued_packets) is not int or not 1 <= self.max_queued_packets <= 65536:
            raise ValueError("invalid queued packet limit")
        if type(self.max_queued_bytes) is not int or self.max_queued_bytes < 1:
            raise ValueError("invalid queued byte limit")


@dataclass(frozen=True, slots=True)
class WindowUpdate:
    new_packets: tuple[MacPacket,...] = ()
    retransmissions: tuple[MacPacket,...] = ()
    outcomes: tuple[ArqOutcome,...] = ()

    @property
    def outbound(self) -> tuple[MacPacket,...]:
        return self.retransmissions+self.new_packets


@dataclass(frozen=True, slots=True)
class WindowSubmission:
    request_id: int
    message_id: int
    first_sequence: int
    last_sequence: int
    total_packets: int
    update: WindowUpdate


@dataclass(frozen=True, slots=True)
class WindowFeedbackResult:
    event: FeedbackEvent
    update: WindowUpdate


@dataclass(frozen=True, slots=True)
class WindowSnapshot:
    active: bool
    window_packets: int
    send_base: int
    next_queued_sequence: int | None
    highest_released_sequence: int
    queued_packets: int
    queued_bytes: int
    prepared_packets: int
    released_packets: int
    cancelled_queued_packets: int
    arq: ArqSnapshot


@dataclass(frozen=True, slots=True)
class _Queued:
    packet: MacPacket
    message_id: int
    request_id: int


class SlidingWindowEndpoint(SelectiveRepeatEndpoint):
    """One queued data/feedback/ARQ path per established local session.

    A bounded FIFO holds prepared (not yet registered or timed) packets.
    The fixed selective-repeat sequence span starts at the oldest unresolved
    released reliable packet. Later ACKs do not slide past a missing base.
    """

    def __init__(self,endpoint: ConnectionEndpoint,
                 window_config: SlidingWindowConfig | None = None,
                 arq_config: ArqConfig | None = None,
                 feedback_config: FeedbackConfig | None = None,
                 sequencing_config: SequencingConfig | None = None,
                 fragmentation_config: FragmentationConfig | None = None):
        if window_config is not None and not isinstance(window_config,SlidingWindowConfig):
            raise ValueError("expected sliding window configuration")
        if feedback_config is not None and not isinstance(feedback_config,FeedbackConfig):
            raise ValueError("expected feedback configuration")
        if sequencing_config is not None and not isinstance(sequencing_config,SequencingConfig):
            raise ValueError("expected sequencing configuration")
        self.window_config = window_config if window_config is not None else SlidingWindowConfig()
        fc = feedback_config if feedback_config is not None else FeedbackConfig()
        sc = sequencing_config if sequencing_config is not None else SequencingConfig()
        if self.window_config.window_packets > min(fc.max_pending_packets,sc.observation_window):
            raise ValueError("send window exceeds feedback or receive observation capacity")
        super().__init__(endpoint,arq_config,fc,sc,fragmentation_config)
        self._queue: OrderedDict[int,_Queued] = OrderedDict()
        self._queued_bytes = 0
        self._prepared = self._released = self._highest_released = self._cancelled_queued = 0

    def _drop_queued(self,sequence):
        record = self._queue.pop(sequence)
        self._queued_bytes -= record.packet.wire_size
        return record

    def _finish(self,mid,state,reason,now_ns,failed_sequence=None,closed=False):
        # The ARQ message's outstanding set covers both in-flight and queued
        # fragments. Discard unreleased siblings before the base implementation
        # removes released siblings and their registered feedback.
        record = self._messages[mid]
        for sequence in sorted(record.outstanding):
            if sequence in self._queue:
                self._drop_queued(sequence)
                record.outstanding.remove(sequence)
                self._cancelled_queued += 1
        return super()._finish(mid,state,reason,now_ns,failed_sequence,closed)

    def _advance(self,now_ns):
        feedback,outcomes = super()._advance(now_ns)
        if not feedback.active:
            # Unreleased best-effort traffic has no reliable message record.
            self._cancelled_queued += len(self._queue)
            self._queue.clear()
            self._queued_bytes = 0
        return feedback,outcomes

    def _release(self,now_ns) -> tuple[MacPacket,...]:
        released = []
        width = self.window_config.window_packets
        while self._queue and len(released) < width:
            sequence = next(iter(self._queue))
            base = min(self._pending) if self._pending else sequence
            if sequence-base >= width:
                break
            item = self._queue[sequence]
            packet = item.packet
            reliable = packet.policy == DeliveryPolicy.RELIABLE
            if reliable and self._pending_bytes+packet.wire_size > self.config.max_pending_bytes:
                break
            if reliable:
                self._feedback._register(sequence,packet,item.request_id,item.message_id)
                self._pending[sequence] = _Pending(
                    packet,item.message_id,item.request_id,1,now_ns,
                    now_ns+self.config.retry_timeout_ns)
                self._pending_bytes += packet.wire_size
            self._drop_queued(sequence)
            self._initial += 1
            self._released += 1
            self._highest_released = sequence
            released.append(packet)
        return tuple(released)

    def submit(self,request: ServiceRequest,now_ns: int) -> WindowSubmission:
        feedback,_ = self._advance(now_ns)
        if not feedback.active:
            raise ValueError("sliding-window session closed")
        self._endpoint.limits.check_request(request)
        cap = self.fragment_payload_bytes
        count = (len(request.payload)+cap-1)//cap
        wire_bytes = len(request.payload)+count*SEQUENCED_OVERHEAD_BYTES
        if (len(self._queue)+count > self.window_config.max_queued_packets
                or self._queued_bytes+wire_bytes > self.window_config.max_queued_bytes):
            raise BufferError("sliding-window queue capacity exceeded")
        reliable = request.policy == DeliveryPolicy.RELIABLE
        largest_pdu = min(cap,len(request.payload))+SEQUENCED_OVERHEAD_BYTES
        if reliable and largest_pdu > self.config.max_pending_bytes:
            raise BufferError("one reliable packet exceeds in-flight byte capacity")
        # Generate sequential identities, but register feedback and start
        # timers only when individual packets are actually released.
        batch = self._feedback._prepare(request,now_ns)
        if reliable:
            self._messages[batch.message_id] = _Message(
                batch.request_id,len(batch.packets),
                set(range(batch.first_sequence,batch.last_sequence+1)))
        for sequence,packet in enumerate(batch.packets,batch.first_sequence):
            self._queue[sequence] = _Queued(packet,batch.message_id,batch.request_id)
            self._queued_bytes += packet.wire_size
        self._prepared += len(batch.packets)
        update = WindowUpdate(new_packets=self._release(now_ns))
        return WindowSubmission(batch.request_id,batch.message_id,batch.first_sequence,
                                batch.last_sequence,len(batch.packets),update)

    def poll(self,now_ns: int) -> WindowUpdate:
        update = super().poll(now_ns)
        return WindowUpdate(self._release(now_ns),update.retransmissions,update.outcomes)

    def on_feedback(self,packet: MacPacket,now_ns: int) -> WindowFeedbackResult:
        result = super().on_feedback(packet,now_ns)
        # Only an ACK or terminal outcome can free in-flight capacity here.
        new = ()
        if result.event.disposition == FeedbackDisposition.ACKNOWLEDGED or result.update.outcomes:
            new = self._release(now_ns)
        return WindowFeedbackResult(result.event,
                                    WindowUpdate(new,result.update.retransmissions,result.update.outcomes))

    def cancel(self,message_id: int,now_ns: int) -> WindowUpdate:
        update = super().cancel(message_id,now_ns)
        return WindowUpdate(self._release(now_ns),update.retransmissions,update.outcomes)

    def snapshot(self,now_ns: int) -> WindowSnapshot:
        arq = super().snapshot(now_ns)
        next_queued = next(iter(self._queue),None)
        base = (min(self._pending) if self._pending else
                next_queued if next_queued is not None else
                arq.feedback.sequencing.last_generated_sequence+1)
        return WindowSnapshot(arq.active,self.window_config.window_packets,base,next_queued,
                              self._highest_released,len(self._queue),self._queued_bytes,
                              self._prepared,self._released,self._cancelled_queued,arq)
