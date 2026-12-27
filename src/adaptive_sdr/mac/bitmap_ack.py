"""Phase 9.10 — bounded positive bitmap acknowledgements for sliding-window ARQ.

Negative feedback remains individual. An unset bit makes no claim about
packet loss; sender timers and explicit NACKs still drive selective retries.
"""
from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import struct

from adaptive_sdr.mac.architecture import DeliveryPolicy, UINT64_MAX, _uint
from adaptive_sdr.mac.arq import ArqConfig, ArqOutcome
from adaptive_sdr.mac.connection import ConnectionEndpoint, CONTROL_STREAM
from adaptive_sdr.mac.feedback import (
    FeedbackConfig, FeedbackDisposition, FeedbackEvent, FeedbackKind, FeedbackMessage)
from adaptive_sdr.mac.fragmentation import FragmentationConfig
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES, MacPacket, PacketKind
from adaptive_sdr.mac.sequencing import SequencedFragment, SequencingConfig, SequenceDisposition
from adaptive_sdr.mac.sliding_window import (
    SlidingWindowConfig, SlidingWindowEndpoint, WindowSnapshot, WindowUpdate)

_MAGIC = b"ABAK"
_VERSION = 1
_HEADER = struct.Struct("!4sBBH16sQ")
_ENTRY = struct.Struct("!QQ")
BITMAP_FINGERPRINT_BYTES = 8
BITMAP_FIXED_PDU_BYTES = MAC_OVERHEAD_BYTES+_HEADER.size+BITMAP_FINGERPRINT_BYTES
MAX_BITMAP_BITS = 256


def _digest(session_id,entries):
    h = hashlib.sha256(b"ASDR-bitmap-entries-v1"+session_id)
    for sequence,pid in entries:
        h.update(_ENTRY.pack(sequence,pid))
    return h.digest()[:BITMAP_FINGERPRINT_BYTES]


@dataclass(frozen=True, slots=True)
class BitmapAckMessage:
    session_id: bytes
    base_sequence: int
    span: int
    bitmap: bytes
    fingerprint: bytes

    def __post_init__(self):
        if not isinstance(self.session_id,bytes) or len(self.session_id) != 16:
            raise ValueError("expected 16-byte session ID")
        _uint(self.base_sequence,UINT64_MAX,"bitmap base")
        if (not self.base_sequence or type(self.span) is not int
                or not 1 <= self.span <= MAX_BITMAP_BITS
                or self.base_sequence+self.span-1 > UINT64_MAX):
            raise ValueError("invalid bitmap range")
        if not isinstance(self.bitmap,bytes) or len(self.bitmap) != (self.span+7)//8:
            raise ValueError("invalid bitmap byte length")
        bits = int.from_bytes(self.bitmap,"little")
        if not bits & 1 or not bits & (1 << (self.span-1)) or bits >> self.span:
            raise ValueError("noncanonical bitmap or nonzero padding")
        if not isinstance(self.fingerprint,bytes) or len(self.fingerprint) != BITMAP_FINGERPRINT_BYTES:
            raise ValueError("invalid bitmap entry fingerprint")

    @property
    def sequences(self) -> tuple[int,...]:
        bits = int.from_bytes(self.bitmap,"little")
        return tuple(self.base_sequence+i for i in range(self.span) if bits & (1 << i))

    @classmethod
    def from_entries(cls,session_id: bytes,entries: dict[int,int]):
        if not isinstance(entries,dict) or not 1 <= len(entries) <= MAX_BITMAP_BITS:
            raise ValueError("nonempty bounded bitmap entries required")
        if not isinstance(session_id,bytes) or len(session_id) != 16:
            raise ValueError("expected 16-byte session ID")
        for seq,pid in entries.items():
            _uint(seq,UINT64_MAX,"packet sequence")
            _uint(pid,UINT64_MAX,"packet ID")
            if not seq:
                raise ValueError("sequence zero is reserved")
        ordered = sorted(entries.items())
        base = ordered[0][0]
        span = ordered[-1][0]-base+1
        if span > MAX_BITMAP_BITS:
            raise ValueError("bitmap entry range exceeds limit")
        bits = sum(1 << (seq-base) for seq,_ in ordered)
        return cls(session_id,base,span,bits.to_bytes((span+7)//8,"little"),
                   _digest(session_id,ordered))

    def matches(self,entries: dict[int,int]) -> bool:
        if not isinstance(entries,dict) or set(entries) != set(self.sequences):
            return False
        try:
            return self == self.from_entries(self.session_id,entries)
        except ValueError:
            return False

    def encode(self) -> bytes:
        return (_HEADER.pack(_MAGIC,_VERSION,0,self.span,self.session_id,self.base_sequence)
                +self.bitmap+self.fingerprint)

    @classmethod
    def decode(cls,body: bytes):
        if not isinstance(body,bytes) or len(body) < _HEADER.size+1+BITMAP_FINGERPRINT_BYTES:
            raise ValueError("truncated bitmap ACK")
        magic,version,flags,span,session,base = _HEADER.unpack_from(body)
        if magic != _MAGIC or version != _VERSION or flags:
            raise ValueError("unsupported bitmap format")
        if not 1 <= span <= MAX_BITMAP_BITS or len(body) != _HEADER.size+(span+7)//8+BITMAP_FINGERPRINT_BYTES:
            raise ValueError("invalid bitmap encoded length")
        return cls(session,base,span,body[_HEADER.size:-BITMAP_FINGERPRINT_BYTES],
                   body[-BITMAP_FINGERPRINT_BYTES:])

    @staticmethod
    def _packet_id(source,destination,body):
        return int.from_bytes(hashlib.sha256(
            b"ASDR-bitmap-ack-v1"+struct.pack("!II",source,destination)+body).digest()[:8],"big")

    def to_packet(self,source: int,destination: int) -> MacPacket:
        body = self.encode()
        p = MacPacket(source,destination,0,CONTROL_STREAM,PacketKind.CONTROL,
                      DeliveryPolicy.BEST_EFFORT,body)
        if p.broadcast:
            raise ValueError("bitmap ACK requires unicast")
        return MacPacket(source,destination,self._packet_id(source,destination,body),
                         CONTROL_STREAM,PacketKind.CONTROL,DeliveryPolicy.BEST_EFFORT,body)

    @classmethod
    def from_packet(cls,packet: MacPacket):
        if (not isinstance(packet,MacPacket) or packet.kind != PacketKind.CONTROL
                or packet.broadcast or packet.policy != DeliveryPolicy.BEST_EFFORT
                or packet.stream_id != CONTROL_STREAM):
            raise ValueError("not a bitmap ACK control packet")
        msg = cls.decode(packet.payload)
        if packet.packet_id != cls._packet_id(packet.source,packet.destination,packet.payload):
            raise ValueError("bitmap packet ID mismatch")
        return msg


@dataclass(frozen=True, slots=True)
class BitmapAckConfig:
    max_bitmap_bits: int = 64
    flush_after_packets: int = 8
    flush_timeout_ns: int = 10_000_000

    def __post_init__(self):
        if type(self.max_bitmap_bits) is not int or not 1 <= self.max_bitmap_bits <= MAX_BITMAP_BITS:
            raise ValueError("invalid bitmap span limit")
        if (type(self.flush_after_packets) is not int
                or not 1 <= self.flush_after_packets <= self.max_bitmap_bits):
            raise ValueError("invalid bitmap flush count")
        if type(self.flush_timeout_ns) is not int or self.flush_timeout_ns < 1:
            raise ValueError("invalid bitmap flush timeout")


class BitmapDisposition(str,Enum):
    APPLIED = "applied"
    UNMATCHED = "unmatched"
    INVALID = "invalid"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class BitmapFeedbackEvent:
    disposition: BitmapDisposition
    message: BitmapAckMessage | None = None
    acknowledged_sequences: tuple[int,...] = ()


@dataclass(frozen=True, slots=True)
class BitmapUpdate:
    new_packets: tuple[MacPacket,...] = ()
    retransmissions: tuple[MacPacket,...] = ()
    outcomes: tuple[ArqOutcome,...] = ()
    feedback: tuple[MacPacket,...] = ()

    @property
    def outbound(self) -> tuple[MacPacket,...]:
        return self.feedback+self.retransmissions+self.new_packets

    @classmethod
    def from_window(cls,update: WindowUpdate,feedback=()):
        return cls(update.new_packets,update.retransmissions,update.outcomes,feedback)


@dataclass(frozen=True, slots=True)
class BitmapFeedbackResult:
    event: FeedbackEvent | None
    bitmap: BitmapFeedbackEvent | None
    update: BitmapUpdate


@dataclass(frozen=True, slots=True)
class BitmapSnapshot:
    active: bool
    pending_ack_entries: int
    flush_deadline_ns: int | None
    logical_acks_coalesced: int
    bitmap_packets_generated: int
    bitmap_entries_generated: int
    bitmap_packets_applied: int
    bitmap_entries_acknowledged: int
    invalid_bitmaps: int
    unmatched_bitmaps: int
    window: WindowSnapshot


class BitmapAckEndpoint(SlidingWindowEndpoint):
    """Sliding window with batched positive feedback and individual NACKs."""

    def __init__(self,endpoint: ConnectionEndpoint,
                 bitmap_config: BitmapAckConfig | None = None,
                 window_config: SlidingWindowConfig | None = None,
                 arq_config: ArqConfig | None = None,
                 feedback_config: FeedbackConfig | None = None,
                 sequencing_config: SequencingConfig | None = None,
                 fragmentation_config: FragmentationConfig | None = None):
        if not isinstance(endpoint,ConnectionEndpoint) or endpoint.session is None:
            raise ValueError("bitmap ACK requires an established connection")
        if bitmap_config is not None and not isinstance(bitmap_config,BitmapAckConfig):
            raise ValueError("expected bitmap ACK configuration")
        self.bitmap_config = bitmap_config if bitmap_config is not None else BitmapAckConfig()
        if arq_config is not None and not isinstance(arq_config,ArqConfig):
            raise ValueError("expected ARQ configuration")
        ac = arq_config if arq_config is not None else ArqConfig()
        if self.bitmap_config.flush_timeout_ns >= ac.retry_timeout_ns:
            raise ValueError("bitmap flush timeout must be shorter than ARQ retry timeout")
        if BITMAP_FIXED_PDU_BYTES+(self.bitmap_config.max_bitmap_bits+7)//8 > endpoint.session.agreed_pdu_bytes:
            raise ValueError("bitmap ACK exceeds negotiated PDU limit")
        super().__init__(endpoint,window_config,ac,feedback_config,
                         sequencing_config,fragmentation_config)
        self._session = endpoint.session
        self._session_bytes = bytes.fromhex(self._session.session_id)
        self._dirty: dict[int,int] = {}
        self._flush_deadline = None
        # Retain enough released reliable fingerprints to validate a mixed
        # old/new bitmap containing a currently pending sequence. The sender
        # cannot release beyond one send window past that pending sequence;
        # a bitmap may include another MAX_BITMAP_BITS-1 older positions.
        self._sent_size = self.window_config.window_packets+MAX_BITMAP_BITS
        self._sent: list[tuple[int,int] | None] = [None]*self._sent_size
        self._logical = self._bitmap_generated = self._entries_generated = 0
        self._bitmap_applied = self._entries_acknowledged = self._invalid_bitmaps = self._unmatched_bitmaps = 0

    def _advance(self,now_ns):
        feedback,outcomes = super()._advance(now_ns)
        if not feedback.active:
            self._dirty.clear()
            self._flush_deadline = None
        return feedback,outcomes

    def _release(self,now_ns):
        packets = super()._release(now_ns)
        for packet in packets:
            if packet.policy == DeliveryPolicy.RELIABLE:
                seq = SequencedFragment.from_packet(packet).sequence
                self._sent[seq % self._sent_size] = (seq,packet.packet_id)
        return packets

    def _flush(self):
        result = []
        ordered = sorted(self._dirty.items())
        i = 0
        while i < len(ordered):
            base = ordered[i][0]
            j = i+1
            while j < len(ordered) and ordered[j][0]-base < self.bitmap_config.max_bitmap_bits:
                j += 1
            entries = dict(ordered[i:j])
            msg = BitmapAckMessage.from_entries(self._session_bytes,entries)
            result.append(msg.to_packet(self._endpoint.local_address,self._endpoint.peer_address))
            self._entries_generated += len(entries)
            i = j
        self._bitmap_generated += len(result)
        self._dirty.clear()
        self._flush_deadline = None
        return tuple(result)

    def _flush_due(self,now_ns):
        if self._flush_deadline is not None and now_ns >= self._flush_deadline:
            return self._flush()
        return ()

    def on_data(self,packet: MacPacket,now_ns: int):
        result = super().on_data(packet,now_ns)
        replies = []
        saw_ack = False
        for wire in result.data.feedback:
            msg = FeedbackMessage.from_packet(wire)
            if msg.kind == FeedbackKind.ACK:
                saw_ack = True
                self._logical += 1
                if not self._dirty:
                    self._flush_deadline = now_ns+self.bitmap_config.flush_timeout_ns
                self._dirty[msg.sequence] = msg.data_packet_id
            else:
                replies.append(wire)
        if (len(self._dirty) >= self.bitmap_config.flush_after_packets
                or (saw_ack and result.data.received.disposition == SequenceDisposition.DUPLICATE)):
            replies.extend(self._flush())
        else:
            replies.extend(self._flush_due(now_ns))
        return replace(result,data=replace(result.data,feedback=tuple(replies)))

    def poll(self,now_ns: int) -> BitmapUpdate:
        update = super().poll(now_ns)
        return BitmapUpdate.from_window(update,self._flush_due(now_ns))

    def flush_feedback(self,now_ns: int) -> BitmapUpdate:
        """Explicitly emit accumulated ACKs at an application burst boundary."""
        feedback,outcomes = self._advance(now_ns)
        return BitmapUpdate(outcomes=outcomes,feedback=self._flush() if feedback.active else ())

    def _before_bitmap_ack(self,matched,now_ns):
        """Optional timing observation hook, before pending state is removed."""
        pass

    def on_feedback(self,packet: MacPacket,now_ns: int) -> BitmapFeedbackResult:
        if not isinstance(packet,MacPacket) or not packet.payload.startswith(_MAGIC):
            result = super().on_feedback(packet,now_ns)
            return BitmapFeedbackResult(result.event,None,BitmapUpdate.from_window(result.update))

        feedback,outcomes = self._advance(now_ns)
        if not feedback.active:
            event = BitmapFeedbackEvent(BitmapDisposition.CLOSED)
            return BitmapFeedbackResult(None,event,BitmapUpdate(outcomes=outcomes))
        try:
            if (packet.source != self._endpoint.peer_address or packet.destination != self._endpoint.local_address
                    or packet.wire_size > self._session.agreed_pdu_bytes):
                raise ValueError("invalid bitmap ACK address or size")
            msg = BitmapAckMessage.from_packet(packet)
            if msg.session_id != self._session_bytes:
                raise ValueError("bitmap session mismatch")
        except ValueError:
            self._invalid_bitmaps += 1
            event = BitmapFeedbackEvent(BitmapDisposition.INVALID)
            return BitmapFeedbackResult(None,event,BitmapUpdate(outcomes=outcomes))

        matched = tuple(seq for seq in msg.sequences if seq in self._pending)
        if not matched:
            self._unmatched_bitmaps += 1
            event = BitmapFeedbackEvent(BitmapDisposition.UNMATCHED,msg)
            return BitmapFeedbackResult(None,event,BitmapUpdate(outcomes=outcomes))

        entries = {}
        for seq in msg.sequences:
            item = self._sent[seq % self._sent_size]
            if item is None or item[0] != seq:
                break
            entries[seq] = item[1]
        if not msg.matches(entries):
            self._invalid_bitmaps += 1
            event = BitmapFeedbackEvent(BitmapDisposition.INVALID,msg)
            return BitmapFeedbackResult(None,event,BitmapUpdate(outcomes=outcomes))

        # Validate the entire bitmap before changing any pending record.
        # Apply all logical ACKs first, then slide/release the next burst once.
        self._before_bitmap_ack(matched,now_ns)
        for seq in matched:
            pending = self._feedback._acknowledge_registered(seq,entries[seq])
            logical = FeedbackEvent(FeedbackDisposition.ACKNOWLEDGED,pending=pending)
            result = self._apply_feedback_event(logical,now_ns)
            outcomes += result.update.outcomes
        self._bitmap_applied += 1
        self._entries_acknowledged += len(matched)
        event = BitmapFeedbackEvent(BitmapDisposition.APPLIED,msg,matched)
        return BitmapFeedbackResult(None,event,BitmapUpdate(
            new_packets=self._release(now_ns),outcomes=outcomes))

    def snapshot(self,now_ns: int) -> BitmapSnapshot:
        window = super().snapshot(now_ns)
        return BitmapSnapshot(window.active,len(self._dirty),self._flush_deadline,self._logical,
                              self._bitmap_generated,self._entries_generated,self._bitmap_applied,
                              self._entries_acknowledged,self._invalid_bitmaps,self._unmatched_bitmaps,window)
