"""Desktop adapter for the existing receiver-feedback-gated AI MAC runtime."""

from __future__ import annotations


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
