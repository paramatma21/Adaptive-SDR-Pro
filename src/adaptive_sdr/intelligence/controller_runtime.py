"""Phase 11 runtime bridge from accepted MAC receiver feedback to TDD TX.

The bridge applies AI-selected modulation/coding to newly prepared DATA
bursts. CONTROL and retransmission traffic remain on the robust profile.
It never sends IQ, changes radio gain, or treats local TX completion as peer
delivery; delivery learning requires an explicit receiver outcome.
"""
from dataclasses import dataclass
from math import isfinite
from types import SimpleNamespace

from adaptive_sdr.intelligence.advanced_controller import (
    AIDecision, AdvancedAIController,
)
from adaptive_sdr.mac.channel_feedback import ReceivedQuality
from adaptive_sdr.mac.packet import MacPacket, PacketKind


@dataclass(frozen=True, slots=True)
class AIAdaptiveBurst:
    burst: object
    decision: AIDecision
    modulation: str
    coding: str
    reason: str


class AdvancedAIMacRuntime:
    """Connect accepted Phase 9 channel reports to actual MAC/PHY preparation.

    Call update_receiver_feedback only with the latest report accepted by the
    session-bound ChannelFeedbackEndpoint. BER, packet loss and queue metrics
    are explicit receiver/MAC measurements, never inferred from SNR alone.
    """

    def __init__(self, port, controller=None, *, feedback_endpoint=None,
                 max_feedback_age_ns=66_000_000):
        if type(max_feedback_age_ns) is not int or max_feedback_age_ns <= 0:
            raise ValueError("max_feedback_age_ns must be a positive integer")
        if not callable(getattr(port, "prepare", None)):
            raise ValueError("port must provide the TDD prepare operation")
        if controller is not None and not isinstance(controller, AdvancedAIController):
            raise ValueError("expected AdvancedAIController")
        self.port = port
        self.controller = controller or AdvancedAIController()
        self.max_feedback_age_ns = max_feedback_age_ns
        if feedback_endpoint is not None:
            if (not callable(getattr(feedback_endpoint, "latest", None))
                    or not callable(getattr(feedback_endpoint, "_check_port", None))):
                raise ValueError("feedback_endpoint must be a session-bound MAC feedback endpoint")
            feedback_endpoint._check_port(port)
        self.feedback_endpoint = feedback_endpoint
        self._last_report_sequence = 0
        self._accepted_reports = 0
        self._prepared_data = 0
        self._prepared_control = 0
        self._prepared_retry = 0

    def update_receiver_feedback(self, received, *, now_ns, ber, packet_loss,
                                 rtt_ms=0.0, jitter_ms=0.0,
                                 queue_depth=0, throughput_bps=0.0):
        """Consume one accepted, fresh ReceivedQuality from the MAC endpoint."""
        if not isinstance(received, ReceivedQuality):
            raise ValueError("expected accepted ReceivedQuality from MAC feedback")
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("invalid receiver-feedback clock")
        if received.report.sequence <= self._last_report_sequence:
            raise ValueError("duplicate or out-of-order receiver feedback")
        if (self.feedback_endpoint is not None
                and self.feedback_endpoint.latest(now_ns) is not received):
            raise ValueError("receiver report is not the latest accepted report for the bound session")
        age_ns = received.age_ns(now_ns)
        if age_ns < 0:
            raise ValueError("receiver feedback is from the future")
        if age_ns > self.max_feedback_age_ns:
            raise ValueError("receiver feedback is stale")
        snapshot = self.controller.update_mac_quality_report(
            received.report, ber=ber, packet_loss=packet_loss,
            rtt_ms=rtt_ms, jitter_ms=jitter_ms,
            queue_depth=queue_depth, throughput_bps=throughput_bps,
        )
        self._last_report_sequence = received.report.sequence
        self._accepted_reports += 1
        return snapshot

    def update_latest_feedback(self, *, now_ns, ber, packet_loss,
                               rtt_ms=0.0, jitter_ms=0.0,
                               queue_depth=0, throughput_bps=0.0):
        """Read the latest fresh report from the bound session endpoint."""
        if self.feedback_endpoint is None:
            raise RuntimeError("no session-bound feedback endpoint was configured")
        received = self.feedback_endpoint.latest(now_ns)
        if received is None:
            return None
        return self.update_receiver_feedback(
            received, now_ns=now_ns, ber=ber, packet_loss=packet_loss,
            rtt_ms=rtt_ms, jitter_ms=jitter_ms,
            queue_depth=queue_depth, throughput_bps=throughput_bps,
        )

    def prepare(self, packet, phy_sequence, now_ns, *, retry=False):
        """Prepare a TDD burst using the current AI decision or robust fallback."""
        if not isinstance(packet, MacPacket):
            raise ValueError("expected MacPacket")
        if type(phy_sequence) is not int or phy_sequence < 0:
            raise ValueError("invalid PHY sequence")
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("invalid TDD clock")
        if type(retry) is not bool:
            raise ValueError("retry must be boolean")

        decision = self.controller.decide(now_ns / 1_000_000_000)
        if packet.kind is PacketKind.CONTROL:
            modulation, coding, reason = "BPSK", "repetition", "control_robust"
            self._prepared_control += 1
        elif retry:
            modulation, coding, reason = "BPSK", "repetition", "retry_robust"
            self._prepared_retry += 1
        elif decision.reliable:
            modulation, coding, reason = decision.modulation, decision.coding, "ai_receiver_feedback"
            self._prepared_data += 1
        else:
            modulation, coding, reason = "BPSK", "repetition", "stale_or_low_confidence_fallback"
            self._prepared_data += 1

        burst = self.port.prepare(packet, phy_sequence, modulation, coding, now_ns)
        return AIAdaptiveBurst(burst, decision, modulation, coding, reason)

    def record_delivery(self, *, modulation, delivered, bit_errors=None, bits=None):
        """Learn only from a peer delivery/BER outcome reported by the receiver."""
        self.controller.record_delivery(
            modulation=modulation, delivered=delivered,
            bit_errors=bit_errors, bits=bits,
        )

    def snapshot(self):
        return {
            "accepted_receiver_reports": self._accepted_reports,
            "last_feedback_sequence": self._last_report_sequence,
            "prepared_data": self._prepared_data,
            "prepared_control": self._prepared_control,
            "prepared_retries": self._prepared_retry,
            "controller": self.controller.snapshot(),
        }


class AdvancedControllerMediaRuntime:
    """Apply the unified controller's media budget to the Phase 10 media runtime.

    This adapter translates a fresh AIDecision into the existing
    MultimediaAdaptationController input contract. The media runtime retains
    ownership of clean-boundary codec/capture replacement and MAC queue drain.
    """

    def __init__(self, media_runtime):
        if (not callable(getattr(media_runtime, "update_feedback", None))
                or not hasattr(media_runtime, "controller")
                or not hasattr(media_runtime.controller, "config")):
            raise ValueError("expected AdaptiveMediaTransmitRuntime")
        self.media_runtime = media_runtime
        self._last_sequence = -1

    def apply(self, decision, *, now_s, queue_delay_ns=0, jitter_ns=0):
        """Apply current AI resource allocation; return None when unsafe."""
        if not isinstance(decision, AIDecision):
            raise ValueError("expected AIDecision")
        media_sequence = getattr(self.media_runtime.controller, "last_sequence", -1)
        if (not decision.reliable or decision.feedback_sequence is None
                or decision.feedback_sequence <= max(self._last_sequence, media_sequence)):
            return None
        if (isinstance(now_s, bool) or not isinstance(now_s, (int, float))
                or not isfinite(now_s) or now_s < 0):
            raise ValueError("invalid media adaptation time")
        if (decision.decision_at_s is None or now_s < decision.decision_at_s
                or now_s - decision.decision_at_s > self.media_runtime.controller.config.maximum_feedback_age_s
                or decision.confidence < self.media_runtime.controller.config.minimum_confidence):
            return None
        for value in (queue_delay_ns, jitter_ns):
            if type(value) is not int or value < 0:
                raise ValueError("invalid queue delay or jitter")

        config = self.media_runtime.controller.config
        loss = decision.predicted_packet_loss
        media_budget = sum(decision.multimedia_bps.values())
        q = 1.0 / (1.0 + queue_delay_ns / config.target_queue_delay_ns)
        j = 1.0 / (1.0 + jitter_ns / config.target_jitter_ns)
        factor = config.goodput_safety_fraction * q * j * (1.0 - loss)
        if media_budget <= 0 or factor <= 0:
            return None

        # Reverse the existing adaptation controller's safety factors so its
        # usable budget equals the already loss-adjusted AI allocation.
        expected_goodput = (
            media_budget + config.control_reserve_bps
        ) / factor
        plan = SimpleNamespace(
            reason="selected",
            profile=(decision.modulation, decision.coding),
            feedback_sequence=decision.feedback_sequence,
            feedback_age_s=0.0,
            expected_goodput_bps=expected_goodput,
            probability=decision.confidence,
        )
        result = self.media_runtime.update_feedback(
            plan, now_s=now_s, loss_rate=loss,
            queue_delay_ns=queue_delay_ns, jitter_ns=jitter_ns,
        )
        self._last_sequence = decision.feedback_sequence
        return result
