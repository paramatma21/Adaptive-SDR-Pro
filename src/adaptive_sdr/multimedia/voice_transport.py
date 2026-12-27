"""Phase 10.6: token-bound Opus wire packets and bounded MAC voice transport.

Uses the existing best-effort stream 1, flow credit, ARQ fragmentation and
QoS queue. All operations are serialized with the MAC and PTT controller.
No radio/device is opened; the caller must use the lease guard at actual TX.
"""
from collections import Counter
from dataclasses import dataclass
from enum import Enum
import struct

from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, PhyTxResult, ServiceIndication, UINT64_MAX, _uint,
)
from adaptive_sdr.mac.flow_control import FlowController, FlowDisposition
from adaptive_sdr.mac.packet import MacPacket, PacketKind, validate_unicast
from adaptive_sdr.mac.qos import PrioritizedTransmissionQueue, TrafficClass
from adaptive_sdr.mac.transmission_queue import TxItem
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, EncodedFrame, FrameStamp, MediaKind, MediaCodec, MediaRoute, MediaMacBudget,
)
from adaptive_sdr.multimedia.opus_codec import MAX_OPUS_PACKET_BYTES
from adaptive_sdr.multimedia.ptt import FloorToken, PttAudioUnit, PttController, PttVoiceCodec

_WIRE = struct.Struct("!4sBBH16sIIQQQQIBBIH")
VOICE_HEADER_BYTES = _WIRE.size
VOICE_MAX_BYTES = VOICE_HEADER_BYTES + MAX_OPUS_PACKET_BYTES


@dataclass(frozen=True, slots=True)
class VoicePacket:
    """Versioned single Opus access unit; capture timestamp is sender-local."""
    session_id: bytes
    token: FloorToken
    recipient: int
    frame: EncodedFrame

    def __post_init__(self):
        if not isinstance(self.session_id, bytes) or len(self.session_id) != 16:
            raise ValueError("invalid voice session ID")
        validate_unicast(self.recipient)
        if not isinstance(self.token, FloorToken) or self.token.owner == self.recipient:
            raise ValueError("invalid voice token/address")
        if (not isinstance(self.frame, EncodedFrame) or self.frame.kind != MediaKind.AUDIO
                or self.frame.codec != MediaCodec.OPUS or not isinstance(self.frame.config, AudioConfig)
                or not 1 <= len(self.frame.payload) <= MAX_OPUS_PACKET_BYTES):
            raise ValueError("invalid Opus voice access unit")
        # The capture source uses a fixed frame period and a nonnegative
        # PTS offset. Reject contradictory sequence/timeline metadata.
        if self.frame.stamp.pts_ns < self.frame.stamp.sequence * self.frame.config.duration_ns:
            raise ValueError("invalid voice presentation timeline")

    @property
    def pts_offset_ns(self):
        return self.frame.stamp.pts_ns - self.frame.stamp.sequence * self.frame.config.duration_ns

    def encode(self):
        f = self.frame
        c, s = f.config, f.stamp
        return _WIRE.pack(b"AVOX", 1, 1, 0, self.session_id, self.token.owner,
                          self.recipient, self.token.serial, s.sequence, s.pts_ns,
                          s.captured_ns, c.sample_rate_hz, c.channels, c.frame_ms,
                          c.bitrate_bps, len(f.payload)) + f.payload

    @classmethod
    def decode(cls, payload):
        if not isinstance(payload, bytes) or not VOICE_HEADER_BYTES < len(payload) <= VOICE_MAX_BYTES:
            raise ValueError("invalid voice packet size")
        (magic, version, codec, reserved, session, sender, recipient, serial,
         sequence, pts, captured, rate, channels, frame_ms, bitrate, length) = _WIRE.unpack_from(payload)
        if magic != b"AVOX" or version != 1 or codec != 1 or reserved:
            raise ValueError("unsupported voice wire format")
        if length != len(payload)-VOICE_HEADER_BYTES:
            raise ValueError("voice length mismatch")
        config = AudioConfig(rate, channels, frame_ms, bitrate)
        stamp = FrameStamp(sequence, pts, config.duration_ns, captured)
        frame = EncodedFrame(MediaKind.AUDIO, MediaCodec.OPUS, config, stamp,
                             payload[VOICE_HEADER_BYTES:])
        return cls(session, FloorToken(sender, serial), recipient, frame)


@dataclass(frozen=True, slots=True)
class VoiceTxConfig:
    max_fragments: int = 1
    max_tracked_packets: int = 256

    def __post_init__(self):
        if type(self.max_fragments) is not int or not 1 <= self.max_fragments <= 8:
            raise ValueError("voice fragment allowance must be 1..8")
        if type(self.max_tracked_packets) is not int or not self.max_fragments <= self.max_tracked_packets <= 65536:
            raise ValueError("invalid voice tracking bound")


class VoiceTxDisposition(str, Enum):
    ACCEPTED = "accepted"
    STAGED = "staged"
    INELIGIBLE = "floor_or_deadline"
    DUPLICATE = "duplicate_or_backwards"
    OVERSIZE = "oversize"
    INVALID_PACKET = "invalid_voice_metadata"
    TRACK_LIMIT = "tracking_capacity"
    FLOW_REJECTED = "flow_rejected"
    QUEUE_REJECTED = "deadline_admission_failed"


@dataclass(frozen=True, slots=True)
class VoiceTxResult:
    disposition: VoiceTxDisposition
    packet_ids: tuple[int, ...] = ()
    flow_disposition: FlowDisposition | None = None

    @property
    def accepted(self):
        return self.disposition in (VoiceTxDisposition.ACCEPTED, VoiceTxDisposition.STAGED)


@dataclass(frozen=True, slots=True)
class VoiceTxSnapshot:
    tracked_packets: int
    staged_packets: int
    submissions: tuple[tuple[VoiceTxDisposition, int], ...]
    cancelled_packets: int
    transmitted_packets: int
    failed_packets: int


@dataclass(frozen=True, slots=True)
class _Tracked:
    packet: MacPacket
    unit: PttAudioUnit


class VoiceTransmitter:
    """Exclusive voice producer/lease gate for one bound shared MAC queue.

    Other streams may still use the same FlowController. The caller must
    serialize all MAC operations, use maintain() to flush staged voice,
    and use eligible()/complete() for every lease of that shared queue.
    """
    def __init__(self, controller, flow, config=None):
        if not isinstance(controller, PttController) or not isinstance(flow, FlowController):
            raise ValueError("expected PTT and MAC flow controllers")
        self.config = VoiceTxConfig() if config is None else config
        if not isinstance(self.config, VoiceTxConfig):
            raise ValueError("invalid voice TX configuration")
        queue = flow.queue
        if (not isinstance(queue, PrioritizedTransmissionQueue)
                or dict(queue.qos.stream_classes).get(MediaRoute.AUDIO.stream_id) != TrafficClass.VOICE):
            raise ValueError("requires mapped MAC voice QoS stream")
        # The Phase 9 FlowController binds the established immutable session.
        session = flow._session
        connection = flow._connection
        if (bytes.fromhex(session.session_id) != controller.session_id
                or connection.local_address != controller.local_address
                or connection.peer_address != controller.peer_address):
            raise ValueError("voice controller and MAC belong to different endpoints")
        self.controller, self.flow, self.queue = controller, flow, queue
        self.budget = MediaMacBudget(session.agreed_pdu_bytes, connection.limits.max_sdu_bytes,
                                     self.config.max_fragments)
        if self.budget.max_payload_bytes <= VOICE_HEADER_BYTES:
            raise ValueError("negotiated MAC budget cannot carry a voice packet")
        self._limit = min(queue.config.max_packets, self.config.max_tracked_packets)
        self._records = {}
        self._staged = ()
        self._last_token = None
        self._last_sequence = None
        self._counts = Counter()
        self._cancelled = self._sent = self._failed = 0
        self._authorized_lease = None

    @staticmethod
    def _voice(packet):
        return packet.kind == PacketKind.DATA and packet.stream_id == MediaRoute.AUDIO.stream_id

    def _result(self, disposition, packet_ids=(), flow_disposition=None):
        self._counts[disposition] += 1
        return VoiceTxResult(disposition, tuple(packet_ids), flow_disposition)

    def _forget(self, items, now_ns):
        for record in items:
            pid = record.packet.packet_id
            # An active lease cannot be discarded from FIFO. Its missing
            # registration makes the subsequent timed lease check fail.
            self.queue.discard_best_effort(pid, now_ns)
            if self._records.pop(pid, None) is not None:
                self._cancelled += 1

    def _deadline(self, unit):
        return min(unit.deadline_ns, UINT64_MAX, unit.frame.stamp.captured_ns +
                   self.controller.media.config.audio_max_age_ns)

    def _tighten(self, records, now_ns):
        # FlowController already generated and enqueued this best-effort
        # batch. Coalesce the exact packet IDs at the SAME serialized time
        # using the existing queue API, attaching the original capture age
        # deadline. Never regenerate or retransmit packets.
        if any(r.packet.packet_id not in self._records or
               not self.controller.eligible(r.unit, now_ns) for r in records):
            self._forget(records, now_ns)
            return False
        result = self.queue.enqueue(tuple(TxItem(r.packet, self._deadline(r.unit)) for r in records), now_ns)
        if not result.accepted or result.coalesced != len(records) or result.added:
            # An unexpected missing/changed queue batch is not permission to
            # retry a voice frame. Drop rather than allow fresh queue expiry.
            self._forget(records, now_ns)
            return False
        return True

    def maintain(self, now_ns):
        """Drop obsolete queued audio and reconcile any staged voice batch."""
        _uint(now_ns, UINT64_MAX, "voice TX clock")
        self.controller.transmit_token(now_ns)
        obsolete = [r for r in self._records.values() if not self.controller.eligible(r.unit, now_ns)]
        self._forget(obsolete, now_ns)
        if self._staged and self.flow.flush_staged(now_ns):
            staged, self._staged = self._staged, ()
            self._tighten(staged, now_ns)

    def submit(self, unit, request_id, now_ns):
        if not isinstance(unit, PttAudioUnit):
            raise ValueError("expected locally admitted PTT audio")
        _uint(request_id, UINT64_MAX, "local request ID")
        self.maintain(now_ns)
        if not self.controller.eligible(unit, now_ns):
            return self._result(VoiceTxDisposition.INELIGIBLE)
        sequence = unit.frame.stamp.sequence
        if self._last_token == unit.token and sequence <= self._last_sequence:
            return self._result(VoiceTxDisposition.DUPLICATE)
        # Best effort consumes each valid attempt even when flow credit is
        # unavailable. Do not keep speech in a separate retry backlog.
        self._last_token, self._last_sequence = unit.token, sequence
        if len(unit.frame.payload) > MAX_OPUS_PACKET_BYTES:
            return self._result(VoiceTxDisposition.OVERSIZE)
        try:
            payload = VoicePacket(self.controller.session_id, unit.token,
                                  self.controller.peer_address, unit.frame).encode()
        except ValueError:
            return self._result(VoiceTxDisposition.INVALID_PACKET)
        if len(payload) > self.budget.max_payload_bytes:
            return self._result(VoiceTxDisposition.OVERSIZE)
        request = self.budget.request(MediaRoute.AUDIO, request_id, payload, now_ns)
        fragments = (len(payload)+self.budget.fragment_payload_bytes-1)//self.budget.fragment_payload_bytes
        if len(self._records)+fragments > self._limit:
            return self._result(VoiceTxDisposition.TRACK_LIMIT)
        sub = self.flow.submit(request, now_ns)
        if not sub.accepted:
            return self._result(VoiceTxDisposition.FLOW_REJECTED, flow_disposition=sub.disposition)
        packets = sub.submission.update.new_packets
        if len(packets) != fragments or any(not self._voice(p) or
                p.policy != DeliveryPolicy.BEST_EFFORT or p.packet_id in self._records for p in packets):
            raise RuntimeError("MAC voice batch did not match expected admission")
        records = tuple(_Tracked(p, unit) for p in packets)
        self._records.update((r.packet.packet_id, r) for r in records)
        ids = tuple(r.packet.packet_id for r in records)
        if sub.disposition == FlowDisposition.STAGED:
            self._staged = records
            return self._result(VoiceTxDisposition.STAGED, ids, sub.disposition)
        if not self._tighten(records, now_ns):
            return self._result(VoiceTxDisposition.QUEUE_REJECTED, ids, sub.disposition)
        return self._result(VoiceTxDisposition.ACCEPTED, ids, sub.disposition)

    def prepare_next(self, phy_sequence, now_ns):
        """Prepare using normal MAC scheduling; do not authorize future TX yet."""
        self.maintain(now_ns)
        return self.queue.prepare_next(phy_sequence, now_ns)

    def eligible(self, lease_id, actual_start_ns):
        """Mandatory final check before hardware submission at reserved start."""
        self._authorized_lease = None
        # Do not advance PTT to a future reserved start until that time is
        # actually reached; intervening button release must remain possible.
        if not self.queue.eligible(lease_id, actual_start_ns):
            return False
        active = self.queue.snapshot(actual_start_ns).active
        packet = active.record.packet
        if not self._voice(packet):
            return True
        record = self._records.get(packet.packet_id)
        until = self.controller.transmit_deadline_ns(actual_start_ns)
        if (record is None or record.packet != packet or until is None
                or not self.controller.eligible(record.unit, actual_start_ns)
                or active.end_ns > self._deadline(record.unit) or active.end_ns > until):
            return False
        self._authorized_lease = lease_id
        return True

    def complete(self, lease_id, result):
        """Report real transport outcome; completion itself never sends voice."""
        if not isinstance(result, PhyTxResult):
            raise ValueError("expected TX result")
        active = self.queue.snapshot(result.observed_ns).active
        if active is None or active.lease_id != lease_id:
            raise ValueError("unknown TX lease")
        packet = active.record.packet
        voice = self._voice(packet)
        if voice and result.transmitted and self._authorized_lease != lease_id:
            raise ValueError("voice TX success requires a valid timed lease check")
        self.queue.complete(lease_id, result)
        if voice:
            self._records.pop(packet.packet_id, None)
            self._sent += int(result.transmitted)
            self._failed += int(not result.transmitted)
        self._authorized_lease = None

    def snapshot(self):
        return VoiceTxSnapshot(len(self._records), len(self._staged),
                               tuple((d, self._counts[d]) for d in VoiceTxDisposition),
                               self._cancelled, self._sent, self._failed)


class VoiceRxDisposition(str, Enum):
    ACCEPTED = "accepted"
    WRONG_STREAM = "wrong_stream"
    MALFORMED = "malformed"
    FOREIGN = "foreign_session_or_peer"
    WRONG_FORMAT = "wrong_audio_format"
    INELIGIBLE = "inactive_talk_spurt"
    EXPIRED = "receiver_local_expiry"
    DUPLICATE = "duplicate"
    TOO_OLD = "outside_sequence_window"
    TIMELINE = "inconsistent_timeline"


@dataclass(frozen=True, slots=True)
class ReceivedVoice:
    session_id: bytes
    token: FloorToken
    frame: EncodedFrame
    received_ns: int  # receiver-local; frame capture time stays sender-local
    reordered: bool
    gap_frames: int

    def __post_init__(self):
        if (not isinstance(self.session_id, bytes) or len(self.session_id) != 16
                or not isinstance(self.token, FloorToken) or not isinstance(self.frame, EncodedFrame)
                or self.frame.kind != MediaKind.AUDIO or self.frame.codec != MediaCodec.OPUS
                or type(self.reordered) is not bool):
            raise ValueError("invalid received voice unit")
        _uint(self.received_ns, UINT64_MAX, "voice receive time")
        _uint(self.gap_frames, UINT64_MAX, "voice gap count")
        if self.reordered and self.gap_frames:
            raise ValueError("reordered voice has no forward gap")


@dataclass(frozen=True, slots=True)
class VoiceRxResult:
    disposition: VoiceRxDisposition
    unit: ReceivedVoice | None = None

    @property
    def accepted(self):
        return self.disposition == VoiceRxDisposition.ACCEPTED


class VoiceReceiver:
    """Bounded sequence observation after MAC reassembly, before jitter buffer."""
    def __init__(self, controller, budget, *, window_frames=64, max_receive_age_ns=100_000_000):
        if not isinstance(controller, PttController) or not isinstance(budget, MediaMacBudget):
            raise ValueError("expected PTT controller and MAC media budget")
        if budget.max_payload_bytes <= VOICE_HEADER_BYTES:
            raise ValueError("negotiated MAC budget cannot carry voice")
        if type(window_frames) is not int or not 1 <= window_frames <= 1024:
            raise ValueError("invalid voice sequence window")
        if type(max_receive_age_ns) is not int or not 1 <= max_receive_age_ns <= 5_000_000_000:
            raise ValueError("invalid voice receive age")
        self.controller, self.budget = controller, budget
        self.window_frames, self.max_receive_age_ns = window_frames, max_receive_age_ns
        self._token = self._highest = self._offset = None
        self._bits = 0
        self._mask = (1 << window_frames)-1
        self._counts = Counter()
        self._played_token = self._played_sequence = self._played_end_pts = None

    def _result(self, disposition, unit=None):
        self._counts[disposition] += 1
        return VoiceRxResult(disposition, unit)

    def receive(self, indication, now_ns):
        _uint(now_ns, UINT64_MAX, "voice RX clock")
        # Advance the same serialized PTT clock even for rejected inputs.
        self.controller.transmit_token(now_ns)
        if not isinstance(indication, ServiceIndication) or indication.stream_id != MediaRoute.AUDIO.stream_id:
            return self._result(VoiceRxDisposition.WRONG_STREAM)
        if indication.received_ns > now_ns:
            return self._result(VoiceRxDisposition.MALFORMED)
        if now_ns-indication.received_ns > self.max_receive_age_ns:
            return self._result(VoiceRxDisposition.EXPIRED)
        if len(indication.payload) > self.budget.max_payload_bytes:
            return self._result(VoiceRxDisposition.MALFORMED)
        try:
            packet = VoicePacket.decode(indication.payload)
        except ValueError:
            return self._result(VoiceRxDisposition.MALFORMED)
        if (packet.session_id != self.controller.session_id or packet.token.owner != self.controller.peer_address
                or packet.recipient != self.controller.local_address):
            return self._result(VoiceRxDisposition.FOREIGN)
        if packet.frame.config != self.controller.audio:
            return self._result(VoiceRxDisposition.WRONG_FORMAT)
        if not self.controller.receive_allowed(packet.token, now_ns):
            return self._result(VoiceRxDisposition.INELIGIBLE)
        sequence = packet.frame.stamp.sequence
        reordered = False
        gap = 0
        if packet.token != self._token:
            self._token, self._highest, self._offset = packet.token, sequence, packet.pts_offset_ns
            self._bits = 1
        elif packet.pts_offset_ns != self._offset:
            return self._result(VoiceRxDisposition.TIMELINE)
        elif sequence > self._highest:
            distance = sequence-self._highest
            gap = distance-1
            self._bits = ((self._bits << distance) | 1) & self._mask if distance < self.window_frames else 1
            self._highest = sequence
        else:
            distance = self._highest-sequence
            if distance >= self.window_frames:
                return self._result(VoiceRxDisposition.TOO_OLD)
            bit = 1 << distance
            if self._bits & bit:
                return self._result(VoiceRxDisposition.DUPLICATE)
            self._bits |= bit
            reordered = True
        return self._result(VoiceRxDisposition.ACCEPTED, ReceivedVoice(
            packet.session_id, packet.token, packet.frame, indication.received_ns, reordered, gap))

    def eligible(self, unit, now_ns):
        """Receiver-local age and floor recheck, never sender-clock arithmetic."""
        _uint(now_ns, UINT64_MAX, "voice RX clock")
        self.controller.transmit_token(now_ns)
        return (isinstance(unit, ReceivedVoice) and unit.session_id == self.controller.session_id
                and unit.token.owner == self.controller.peer_address and unit.frame.config == self.controller.audio
                and 0 <= now_ns-unit.received_ns <= self.max_receive_age_ns
                and self.controller.receive_allowed(unit.token, now_ns))

    def decode_immediate(self, unit, codec, now_ns):
        """Optional ordered-only playout until the jitter buffer is implemented."""
        if not isinstance(codec, PttVoiceCodec) or codec.controller is not self.controller:
            raise ValueError("expected matching PTT codec")
        if not self.eligible(unit, now_ns) or unit.reordered:
            return ()
        stamp = unit.frame.stamp
        if unit.token == self._played_token and (stamp.sequence <= self._played_sequence
                or stamp.pts_ns < self._played_end_pts):
            return ()
        decoded = codec.decode_received(unit.token, unit.frame, now_ns)
        if decoded:
            self._played_token = unit.token
            self._played_sequence = stamp.sequence
            self._played_end_pts = stamp.end_pts_ns
        return decoded

    def counts(self):
        return tuple((d, self._counts[d]) for d in VoiceRxDisposition)
