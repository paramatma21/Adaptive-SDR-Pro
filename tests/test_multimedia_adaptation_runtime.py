from types import SimpleNamespace

import pytest

from adaptive_sdr.multimedia.adaptation import MultimediaAdaptationController
from adaptive_sdr.multimedia.adaptation_runtime import (
    AdaptiveMediaRuntimeState,
    AdaptiveMediaTransmitRuntime,
)


def plan(sequence, goodput=3_000_000):
    return SimpleNamespace(
        reason="selected", profile=object(), feedback_sequence=sequence,
        feedback_age_s=0.01, expected_goodput_bps=goodput, probability=0.9,
    )


class FakeSession:
    def __init__(self, decision, events):
        self.decision = decision
        self.events = events
        self.started = False
        self.closed = False

    def start(self):
        assert not self.started
        self.started = True
        self.events.append(("start", self.decision.audio.bitrate_bps,
                            self.decision.video.bitrate_bps))

    def close(self):
        self.closed = True
        self.events.append(("close", self.decision.audio.bitrate_bps,
                            self.decision.video.bitrate_bps))

    def service(self, now_ns=None):
        return ("service", now_ns)

    def prepare_next(self, phy_sequence, now_ns=None):
        return ("prepare", phy_sequence, now_ns)

    def eligible(self, lease_id, actual_start_ns):
        return ("eligible", lease_id, actual_start_ns)

    def complete(self, lease_id, result):
        return ("complete", lease_id, result)


def test_first_feedback_builds_configured_runtime_session_and_delegates():
    events = []
    runtime = AdaptiveMediaTransmitRuntime(
        lambda decision: FakeSession(decision, events),
        MultimediaAdaptationController(),
    )
    snapshot = runtime.update_feedback(plan(1), now_s=1.0)
    assert snapshot.state is AdaptiveMediaRuntimeState.RUNNING
    assert snapshot.rebuilds == 1
    assert runtime.service(123) == ("service", 123)
    assert runtime.prepare_next(7, 124) == ("prepare", 7, 124)
    assert runtime.eligible(8, 125) == ("eligible", 8, 125)
    assert runtime.complete(8, "sent") == ("complete", 8, "sent")
    assert events[0][0] == "start"
    runtime.close()
    assert events[-1][0] == "close"
    assert runtime.snapshot().state is AdaptiveMediaRuntimeState.CLOSED


def test_unchanged_operating_point_does_not_restart_capture_or_codec():
    events = []
    runtime = AdaptiveMediaTransmitRuntime(lambda d: FakeSession(d, events))
    runtime.update_feedback(plan(1), now_s=1.0)
    runtime.update_feedback(plan(2), now_s=1.1)
    runtime.update_feedback(plan(3), now_s=1.2)
    assert runtime.snapshot().rebuilds == 1
    assert [event[0] for event in events] == ["start"]


def test_degraded_feedback_replaces_session_at_clean_boundary():
    events = []
    runtime = AdaptiveMediaTransmitRuntime(lambda d: FakeSession(d, events))
    runtime.update_feedback(plan(1), now_s=1.0)
    runtime.update_feedback(plan(2, goodput=150_000), now_s=1.1,
                            loss_rate=0.25, queue_delay_ns=200_000_000,
                            jitter_ns=60_000_000)
    assert runtime.snapshot().rebuilds == 2
    assert [event[0] for event in events] == ["start", "close", "start"]
    assert events[0][1:] != events[2][1:]


def test_rejected_feedback_does_not_replace_active_session():
    events = []
    runtime = AdaptiveMediaTransmitRuntime(lambda d: FakeSession(d, events))
    runtime.update_feedback(plan(1), now_s=1.0)
    with pytest.raises(ValueError, match="out-of-order"):
        runtime.update_feedback(plan(1), now_s=1.1)
    assert runtime.snapshot().state is AdaptiveMediaRuntimeState.FAILED
    assert [event[0] for event in events] == ["start"]
    runtime.close()
