"""Desktop adapter for the existing receiver-feedback-gated AI MAC runtime."""

from __future__ import annotations


class AIControllerService:
    """Expose the established Phase 11 AI runtime to desktop orchestration.

    The runtime remains the authority for report freshness, session binding,
    confidence and safe modulation decisions. This adapter never fabricates
    receiver feedback or directly transmits IQ.
    """

    def __init__(self, runtime) -> None:
        required = ("update_latest_feedback", "update_receiver_feedback", "prepare", "snapshot")
        if runtime is None or any(not callable(getattr(runtime, name, None)) for name in required):
            raise ValueError("runtime must be an AdvancedAIMacRuntime-compatible instance")
        self._runtime = runtime

    def update_latest_feedback(self, **measurements):
        return self._runtime.update_latest_feedback(**measurements)

    def update_receiver_feedback(self, received, **measurements):
        return self._runtime.update_receiver_feedback(received, **measurements)

    def prepare(self, packet, phy_sequence: int, now_ns: int, *, retry: bool = False):
        return self._runtime.prepare(packet, phy_sequence, now_ns, retry=retry)

    def snapshot(self):
        return self._runtime.snapshot()
