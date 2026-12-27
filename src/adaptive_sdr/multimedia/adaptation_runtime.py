"""Runtime application of AI-selected multimedia operating points.

The factory builds a complete MediaTransmitSession using the supplied
AudioConfig and VideoConfig. A changed operating point replaces the running
capture/codec session at a clean session boundary; no native codec is mutated
while active. The caller supplies the factory so device, source, codec and MAC
ownership remain explicit and testable.
"""
from dataclasses import dataclass
from enum import Enum

from adaptive_sdr.multimedia.adaptation import (
    MultimediaAdaptationController,
    MultimediaAdaptationDecision,
)


class AdaptiveMediaRuntimeState(str, Enum):
    WAITING_FOR_FEEDBACK = "waiting_for_feedback"
    RUNNING = "running"
    FAILED = "failed"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class AdaptiveMediaRuntimeSnapshot:
    state: AdaptiveMediaRuntimeState
    decision: MultimediaAdaptationDecision | None
    rebuilds: int
    error: str | None


class AdaptiveMediaTransmitRuntime:
    """Apply fresh AI feedback to a configured bidirectional media TX session.

    session_factory(decision) must return a MediaTransmitSession-compatible
    object configured with decision.audio and decision.video. The returned
    session owns its capture and codec resources. A changed configuration
    closes the old session before constructing and starting the replacement,
    avoiding overlapping device ownership. A failed replacement leaves the
    runtime FAILED and does not silently continue with obsolete settings.
    """

    _SESSION_METHODS = ("start", "close", "service", "prepare_next",
                        "eligible", "complete")

    def __init__(self, session_factory, controller=None):
        if not callable(session_factory):
            raise ValueError("session_factory must be callable")
        self.session_factory = session_factory
        self.controller = controller or MultimediaAdaptationController()
        if not isinstance(self.controller, MultimediaAdaptationController):
            raise ValueError("expected MultimediaAdaptationController")
        self._state = AdaptiveMediaRuntimeState.WAITING_FOR_FEEDBACK
        self._session = None
        self._decision = None
        self._rebuilds = 0
        self._error = None

    def _new_session(self, decision):
        session = self.session_factory(decision)
        if session is None or not all(
                callable(getattr(session, name, None))
                for name in self._SESSION_METHODS):
            raise TypeError("session factory must return a MediaTransmitSession-compatible object")
        try:
            session.start()
        except Exception:
            try:
                session.close()
            except Exception:
                pass
            raise
        return session

    def update_feedback(self, plan, *, now_s, loss_rate=0.0,
                        queue_delay_ns=0, jitter_ns=0):
        if self._state in (AdaptiveMediaRuntimeState.FAILED,
                           AdaptiveMediaRuntimeState.CLOSED):
            raise RuntimeError(f"adaptive media runtime is {self._state.value}")
        try:
            decision = self.controller.update(
                plan, now_s=now_s, loss_rate=loss_rate,
                queue_delay_ns=queue_delay_ns, jitter_ns=jitter_ns,
            )
            changed = (self._decision is None or
                       decision.audio != self._decision.audio or
                       decision.video != self._decision.video)
            if changed:
                old, self._session = self._session, None
                if old is not None:
                    old.close()
                replacement = self._new_session(decision)
                self._session = replacement
                self._rebuilds += 1
            self._decision = decision
            self._state = AdaptiveMediaRuntimeState.RUNNING
            self._error = None
            return self.snapshot()
        except Exception as exc:
            self._state = AdaptiveMediaRuntimeState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def _running_session(self):
        if self._state is not AdaptiveMediaRuntimeState.RUNNING or self._session is None:
            raise RuntimeError("adaptive media runtime has no active session")
        return self._session

    def service(self, now_ns=None):
        return self._running_session().service(now_ns)

    def prepare_next(self, phy_sequence, now_ns=None):
        return self._running_session().prepare_next(phy_sequence, now_ns)

    def eligible(self, lease_id, actual_start_ns):
        return self._running_session().eligible(lease_id, actual_start_ns)

    def complete(self, lease_id, result):
        return self._running_session().complete(lease_id, result)

    def snapshot(self):
        return AdaptiveMediaRuntimeSnapshot(
            self._state, self._decision, self._rebuilds, self._error,
        )

    def close(self):
        if self._state is AdaptiveMediaRuntimeState.CLOSED:
            return
        session, self._session = self._session, None
        try:
            if session is not None:
                session.close()
        except Exception as exc:
            self._state = AdaptiveMediaRuntimeState.FAILED
            self._error = f"{type(exc).__name__}: {exc}"
            raise
        self._state = AdaptiveMediaRuntimeState.CLOSED

    def __enter__(self):
        if self._state is not AdaptiveMediaRuntimeState.WAITING_FOR_FEEDBACK:
            raise RuntimeError("adaptive media runtime cannot be restarted")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
