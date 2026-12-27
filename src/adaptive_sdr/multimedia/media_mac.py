"""Unified multimedia MAC TX lease lifecycle.

Audio remains behind VoiceTransmitter's PTT/deadline/lease tracking path.
Video SDUs use FlowController admission and the same shared MAC queue. This
module coordinates queue preparation and lease completion without sending IQ
or opening a physical radio.
"""
from dataclasses import dataclass

from adaptive_sdr.mac.flow_control import FlowController, FlowDisposition
from adaptive_sdr.multimedia.architecture import MediaRoute
from adaptive_sdr.multimedia.media_encoding import EncodedMediaBatch
from adaptive_sdr.multimedia.media_packetization import MediaSduBatch, MediaSduPacketizer
from adaptive_sdr.multimedia.ptt import PttAudioUnit
from adaptive_sdr.multimedia.voice_transport import (
    VoiceTransmitter, VoiceTxDisposition, VoiceTxResult,
)


@dataclass(frozen=True, slots=True)
class MediaMacRequestResult:
    request_id: int
    route: MediaRoute
    accepted: bool
    disposition: VoiceTxDisposition | FlowDisposition
    packet_ids: tuple[int, ...] = ()
    flow_disposition: FlowDisposition | None = None


@dataclass(frozen=True, slots=True)
class MediaMacSubmission:
    packetized: MediaSduBatch
    requests: tuple[MediaMacRequestResult, ...]

    @property
    def accepted_count(self):
        return sum(result.accepted for result in self.requests)

    @property
    def rejected_count(self):
        return len(self.requests) - self.accepted_count

    @property
    def all_accepted(self):
        return self.rejected_count == 0


class MediaMacSubmissionCoordinator:
    """Coordinate audio/video admission and one shared MAC TX lease owner.

    All methods must be serialized with other MAC operations. Audio is always
    submitted and authorized through VoiceTransmitter so PTT/deadline checks
    cannot be bypassed. Video uses the same FlowController queue and therefore
    shares its FIFO/QoS scheduler and one-at-a-time lease lifecycle.
    """

    def __init__(self, packetizer, flow, voice_transmitter):
        if not isinstance(packetizer, MediaSduPacketizer):
            raise ValueError("expected multimedia SDU packetizer")
        if not isinstance(flow, FlowController):
            raise ValueError("expected MAC flow controller")
        if not isinstance(voice_transmitter, VoiceTransmitter):
            raise ValueError("expected PTT voice transmitter")
        if voice_transmitter.flow is not flow:
            raise ValueError("voice transmitter and coordinator must use the same flow controller")
        if voice_transmitter.controller is not packetizer.controller:
            raise ValueError("packetizer and voice transmitter must use the same PTT controller")
        if voice_transmitter.budget != packetizer.budget:
            raise ValueError("packetizer and voice transmitter MAC budgets differ")
        self.packetizer = packetizer
        self.flow = flow
        self.voice_transmitter = voice_transmitter

    @staticmethod
    def _voice_result(request, unit, transmitter, now_ns):
        if not isinstance(unit, PttAudioUnit):
            raise RuntimeError("packetized audio is missing its admitted PTT unit")
        result = transmitter.submit(unit, request.request_id, now_ns)
        if not isinstance(result, VoiceTxResult):
            raise RuntimeError("voice transmitter returned an invalid result")
        return MediaMacRequestResult(
            request.request_id, MediaRoute.AUDIO, result.accepted,
            result.disposition, result.packet_ids, result.flow_disposition,
        )

    def submit(self, encoded_batch: EncodedMediaBatch, now_ns: int):
        """Packetize then submit each SDU, preserving each admission outcome."""
        packetized = self.packetizer.packetize(encoded_batch, now_ns)
        results = []

        if packetized.audio is not None:
            if packetized.audio_unit is None:
                raise RuntimeError("audio SDU has no corresponding PTT admission unit")
            results.append(self._voice_result(
                packetized.audio, packetized.audio_unit,
                self.voice_transmitter, now_ns,
            ))
        elif packetized.audio_unit is not None:
            raise RuntimeError("PTT audio unit exists without an audio SDU")

        for request in packetized.video:
            if request.stream_id != MediaRoute.VIDEO.stream_id:
                raise RuntimeError("packetizer emitted a non-video request in the video batch")
            submission = self.flow.submit(request, now_ns)
            packet_ids = ()
            if submission.submission is not None:
                packet_ids = tuple(
                    packet.packet_id
                    for packet in submission.submission.update.new_packets
                )
            results.append(MediaMacRequestResult(
                request.request_id, MediaRoute.VIDEO,
                submission.accepted, submission.disposition, packet_ids,
                submission.disposition,
            ))

        return MediaMacSubmission(packetized, tuple(results))

    def maintain(self, now_ns: int):
        """Advance PTT and staged-flow maintenance; never transmits."""
        self.voice_transmitter.maintain(now_ns)
        if self.voice_transmitter.snapshot().staged_packets:
            return False
        return self.flow.flush_staged(now_ns)

    def prepare_next(self, phy_sequence: int, now_ns: int):
        """Prepare the next shared-queue burst and return its existing TX lease.

        The returned lease contains an encoded adaptive burst, not a hardware
        transmission. The caller must perform eligible() immediately before
        timed IQ submission and complete() with the actual local TX result.
        """
        self.maintain(now_ns)
        return self.voice_transmitter.prepare_next(phy_sequence, now_ns)

    def eligible(self, lease_id: int, actual_start_ns: int):
        """Perform the mandatory final lease/PTT/deadline check."""
        return self.voice_transmitter.eligible(lease_id, actual_start_ns)

    def complete(self, lease_id: int, result):
        """Release a completed local lease; this is not peer delivery/ACK."""
        return self.voice_transmitter.complete(lease_id, result)


    def is_idle(self, now_ns: int):
        """Whether local multimedia traffic has drained before codec replacement."""
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("invalid MAC idle-check clock")
        queue = self.flow.queue.snapshot(now_ns)
        flow = self.flow.snapshot(now_ns)
        voice = self.voice_transmitter.snapshot()
        return (
            queue.occupied_packets == 0
            and flow.staged_packets == 0
            and flow.ledger_messages == 0
            and voice.tracked_packets == 0
            and voice.staged_packets == 0
        )
