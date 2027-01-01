"""Desktop adapter for the existing receiver-feedback-gated AI MAC runtime."""

from __future__ import annotations

from dataclasses import dataclass


class AIControllerService:
    """Expose the established Phase 11 AI runtime to desktop orchestration.

    The runtime remains the authority for report freshness, session binding,
    confidence and safe modulation decisions. This adapter never fabricates
    receiver feedback or directly transmits IQ.
    """

    def __init__(self, runtime, *, receiver_feedback_provider=None) -> None:
        required = ("update_latest_feedback", "update_receiver_feedback", "prepare", "snapshot")
        if runtime is None or any(not callable(getattr(runtime, name, None)) for name in required):
            raise ValueError("runtime must be an AdvancedAIMacRuntime-compatible instance")
        if receiver_feedback_provider is not None and not callable(receiver_feedback_provider):
            raise ValueError("receiver_feedback_provider must be callable")
        self._runtime = runtime
        self._receiver_feedback_provider = receiver_feedback_provider
        self._last_feedback_key = None

    def update_latest_feedback(self, **measurements):
        return self._runtime.update_latest_feedback(**measurements)

    def update_receiver_feedback(self, received, **measurements):
        return self._runtime.update_receiver_feedback(received, **measurements)

    def update_from_latest_feedback(self):
        """Forward only a real accepted MAC report and its measured counters.

        The provider must return a mapping with received, now_ns, ber and
        packet_loss; optional metrics are forwarded unchanged. No values are
        synthesized when the provider has no fresh report.
        """
        if self._receiver_feedback_provider is None:
            return None
        observation = self._receiver_feedback_provider()
        if observation is None:
            return None
        if not isinstance(observation, dict):
            raise TypeError("receiver feedback provider must return a mapping or None")
        required = {"received", "now_ns", "ber", "packet_loss"}
        if not required.issubset(observation):
            raise ValueError("receiver feedback mapping is missing required measured fields")
        values = dict(observation)
        received = values.pop("received")
        now_ns = values.pop("now_ns")
        report = getattr(received, "report", None)
        sequence = getattr(report, "sequence", None)
        session_id = getattr(report, "session_id", None)
        if type(sequence) is not int or session_id is None:
            raise ValueError("received feedback must contain a session-bound report sequence")
        key = (session_id, sequence)
        if key == self._last_feedback_key:
            return None
        result = self._runtime.update_receiver_feedback(
            received, now_ns=now_ns, **values
        )
        self._last_feedback_key = key
        return result

    def prepare(self, packet, phy_sequence: int, now_ns: int, *, retry: bool = False):
        return self._runtime.prepare(packet, phy_sequence, now_ns, retry=retry)

    def snapshot(self):
        return self._runtime.snapshot()

    def close(self):
        """Close the injected AI runtime when it exposes an owned lifecycle."""
        close = getattr(self._runtime, "close", None)
        if callable(close):
            close()
        self._last_feedback_key = None

@dataclass(frozen=True, slots=True)
class MacAdaptiveProfileSnapshot:
    """Actual MAC-side model selection and receiver-feedback state."""

    active: bool
    feedback_fresh: bool
    feedback_sequence: int | None
    feedback_age_ns: int | None
    sinr_db: float | None
    snr_db: float | None
    selected_modulation: str | None
    selected_coding: str | None
    model_prepared: int
    robust_prepared: int
    control_prepared: int
    profile_switches: int


class MacAdaptiveProfileService:
    """Expose the live MAC's feedback-gated compact-ACM transmitter to the GUI.

    The MAC receive path remains the only source of receiver feedback. This
    adapter observes the accepted session-bound quality report and the same
    AdaptiveProfileTransmitter that prepares packets for the real TX queue; it
    does not create synthetic reports or a second modulation decision path.
    """

    def __init__(self, mac_service):
        from adaptive_sdr.desktop.services.mac import MacCommunicationService

        if not isinstance(mac_service, MacCommunicationService):
            raise ValueError("expected a live MacCommunicationService")
        self.mac = mac_service
        self._closed = False

    def _now(self):
        if self._closed:
            raise RuntimeError("adaptive profile service is closed")
        return self.mac.runtime.radio_endpoint.session.hardware_time_ns()

    def update_from_latest_feedback(self):
        """Refresh the view from the real MAC feedback endpoint."""
        return self.snapshot()

    def update_latest_feedback(self, *, now_ns=None):
        """Return the latest accepted report; never synthesize or inject one."""
        now = self._now() if now_ns is None else now_ns
        return self.mac.runtime.node.quality.snapshot(now).latest

    def update_receiver_feedback(self, received, **measurements):
        raise RuntimeError(
            "receiver feedback is accepted only by the live MAC receive pipeline"
        )

    def prepare(self, packet, phy_sequence, now_ns, *, retry=False):
        """Expose the exact transmitter used by the MAC queue for diagnostics."""
        if self._closed:
            raise RuntimeError("adaptive profile service is closed")
        return self.mac.runtime.node.transmitter.prepare(
            packet, phy_sequence, now_ns, retry=retry
        )

    def snapshot(self):
        now = self._now()
        node = self.mac.runtime.node
        quality = node.quality.snapshot(now)
        tx = node.transmitter.snapshot()
        latest = quality.latest
        age = None if latest is None else latest.age_ns(now)
        report = None if latest is None else latest.report
        profile = tx.last_data_profile
        return MacAdaptiveProfileSnapshot(
            active=quality.active,
            feedback_fresh=latest is not None,
            feedback_sequence=None if report is None else report.sequence,
            feedback_age_ns=age,
            sinr_db=None if report is None else report.quality.sinr_db,
            snr_db=None if report is None else report.quality.snr_db,
            selected_modulation=None if profile is None else profile[0],
            selected_coding=None if profile is None else profile[1],
            model_prepared=tx.model_prepared,
            robust_prepared=tx.robust_prepared,
            control_prepared=tx.control_prepared,
            profile_switches=tx.switches,
        )

    def close(self):
        """Close only this read-only adapter; the MAC owns the radio runtime."""
        self._closed = True

