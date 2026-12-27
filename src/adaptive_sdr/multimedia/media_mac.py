"""Phase 10.22 — coordinated multimedia submission to the existing MAC.

Audio remains behind VoiceTransmitter's PTT/deadline/lease tracking path.
Video SDUs use FlowController admission and the shared MAC queue. This module
does not lease or transmit PHY bursts; the existing MAC TX owner does that.
"""
from dataclasses import dataclass

from adaptive_sdr.mac.architecture import PhyTxResult
from adaptive_sdr.mac.flow_control import FlowController, FlowDisposition
from adaptive_sdr.mac.transmission_queue import TxLease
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
    """Serialize one encoded batch into the established audio/video MAC paths.

    The caller owns serialization with all other MAC operations and remains
    responsible for ARQ/credit maintenance and the timed PHY lease lifecycle.
    Video chunks are admitted independently; results preserve partial outcomes.
    """

    def __init__(self, packetizer, flow, voice_transmitter):
        if not isinstance(packetizer, MediaSduPacketizer):
            raise ValueError("expected multimedia SDU packetizer")
        if not isinstance(flow, FlowController):
            raise ValueError("expected MAC flow controller")
        if not isinstance(voice_transmitter, VoiceTransmitter):
            raise ValueError("expected PTT voice transmitter")
        if voice_transmitter.flow is not flow:
            raise ValueError("voice transmitter and coordinator must share one flow controller")
        if voice_transmitter.controller is not packetizer.controller:
            raise ValueError("packetizer and voice transmitter must share one PTT controller")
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
        """Advance existing PTT and staged-flow maintenance; never transmits."""
        self.voice_transmitter.maintain(now_ns)
        if self.voice_transmitter.snapshot().staged_packets:
            return False
        return self.flow.flush_staged(now_ns)


@dataclass(frozen=True, slots=True)
class MediaMacTxOutcome:
    lease_id: int
    phy_sequence: int
    transmitted: bool
    eligible: bool
    completed_ns: int
    reason: str = ""


class MediaMacTxDispatcher:
    """Timed lease dispatcher for the shared multimedia MAC TX queue.

    prepare() obtains the next normal QoS/TDD/adaptive-profile lease.
    execute() must be called at the exact reserved start time; it performs the
    mandatory VoiceTransmitter eligibility gate for every stream, invokes the
    caller's synchronous PHY transport adapter, and reports its real outcome
    through VoiceTransmitter.complete(). The adapter owns hardware submission
    and must return only after it knows the local transport result.
    """

    def __init__(self, voice_transmitter):
        if not isinstance(voice_transmitter, VoiceTransmitter):
            raise ValueError("expected PTT voice transmitter")
        self.voice_transmitter = voice_transmitter
        self._prepared = 0
        self._executed = 0
        self._ineligible = 0
        self._transport_failures = 0

    def prepare(self, phy_sequence: int, now_ns: int):
        lease = self.voice_transmitter.prepare_next(phy_sequence, now_ns)
        if lease is not None:
            self._prepared += 1
        return lease

    def execute(self, lease: TxLease, actual_start_ns: int, transmit):
        if not isinstance(lease, TxLease):
            raise ValueError("expected prepared MAC TX lease")
        if type(actual_start_ns) is not int or actual_start_ns != lease.adaptive.burst.reservation.start_ns:
            raise ValueError("execution must occur at the exact reserved TDD start")
        if not callable(transmit):
            raise ValueError("expected synchronous PHY transport callback")

        if not self.voice_transmitter.eligible(lease.lease_id, actual_start_ns):
            result = PhyTxResult(
                lease.adaptive.burst.phy_sequence, False, actual_start_ns,
                "MAC lease failed final eligibility check",
            )
            self.voice_transmitter.complete(lease.lease_id, result)
            self._ineligible += 1
            self._executed += 1
            return MediaMacTxOutcome(
                lease.lease_id, result.phy_sequence, False, False,
                result.observed_ns, result.reason,
            )

        try:
            result = transmit(lease)
            if not isinstance(result, PhyTxResult):
                raise ValueError("PHY callback must return PhyTxResult")
            if result.phy_sequence != lease.adaptive.burst.phy_sequence:
                raise ValueError("PHY result sequence does not match prepared lease")
            self.voice_transmitter.complete(lease.lease_id, result)
        except Exception as exc:
            failure = PhyTxResult(
                lease.adaptive.burst.phy_sequence, False, actual_start_ns,
                "PHY transport failed: " + str(exc)[:240],
            )
            self.voice_transmitter.complete(lease.lease_id, failure)
            self._transport_failures += 1
            self._executed += 1
            return MediaMacTxOutcome(
                lease.lease_id, failure.phy_sequence, False, True,
                failure.observed_ns, failure.reason,
            )

        self._executed += 1
        return MediaMacTxOutcome(
            lease.lease_id, result.phy_sequence, result.transmitted, True,
            result.observed_ns, result.reason,
        )

    def snapshot(self):
        return {
            "prepared": self._prepared,
            "executed": self._executed,
            "ineligible": self._ineligible,
            "transport_failures": self._transport_failures,
        }
