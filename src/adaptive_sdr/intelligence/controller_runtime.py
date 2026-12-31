"""Phase 11 runtime bridge from accepted MAC receiver feedback to TDD TX.

The bridge applies AI-selected modulation/coding to newly prepared DATA
bursts. CONTROL and retransmission traffic remain on the robust profile.
It never sends IQ, changes radio gain, or treats local TX completion as peer
delivery; delivery learning requires an explicit receiver outcome.
"""
from dataclasses import dataclass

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
