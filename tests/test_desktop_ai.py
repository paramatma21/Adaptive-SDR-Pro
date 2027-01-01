import pytest

from adaptive_sdr.desktop.services.ai import AIControllerService


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def update_latest_feedback(self, **measurements):
        self.calls.append(("latest", measurements))
        return "latest-result"

    def update_receiver_feedback(self, received, **measurements):
        self.calls.append(("received", received, measurements))
        return "received-result"

    def prepare(self, packet, phy_sequence, now_ns, *, retry=False):
        self.calls.append(("prepare", packet, phy_sequence, now_ns, retry))
        return "burst"

    def snapshot(self):
        return {"accepted_receiver_reports": 1}


def test_ai_service_requires_runtime_contract():
    with pytest.raises(ValueError, match="AdvancedAIMacRuntime"):
        AIControllerService(object())


def test_ai_service_delegates_feedback_without_modifying_it():
    runtime = FakeRuntime()
    service = AIControllerService(runtime)
    measurements = {"now_ns": 123, "ber": 0.0, "packet_loss": 0.0}
    assert service.update_latest_feedback(**measurements) == "latest-result"
    assert runtime.calls[-1] == ("latest", measurements)


def test_ai_service_delegates_only_received_feedback():
    runtime = FakeRuntime()
    service = AIControllerService(runtime)
    report = object()
    assert service.update_receiver_feedback(report, now_ns=10, ber=0.0, packet_loss=0.0) == "received-result"
    assert runtime.calls[-1][0:2] == ("received", report)


def test_ai_service_delegates_burst_preparation_and_snapshot():
    runtime = FakeRuntime()
    service = AIControllerService(runtime)
    assert service.prepare("packet", 7, 100, retry=True) == "burst"
    assert runtime.calls[-1] == ("prepare", "packet", 7, 100, True)
    assert service.snapshot()["accepted_receiver_reports"] == 1


def test_ai_service_polls_only_provider_supplied_receiver_measurements():
    runtime = FakeRuntime()
    report = object()
    observations = iter([None, {
        "received": report, "now_ns": 123, "ber": 0.001,
        "packet_loss": 0.02, "rtt_ms": 4.0,
    }])
    service = AIControllerService(runtime, receiver_feedback_provider=lambda: next(observations))

    assert service.update_from_latest_feedback() is None
    assert service.update_from_latest_feedback() == "received-result"
    assert runtime.calls[-1] == (
        "received", report,
        {"now_ns": 123, "ber": 0.001, "packet_loss": 0.02, "rtt_ms": 4.0},
    )


def test_ai_service_rejects_incomplete_feedback_provider_data():
    runtime = FakeRuntime()
    service = AIControllerService(runtime, receiver_feedback_provider=lambda: {"ber": 0.1})
    with pytest.raises(ValueError, match="missing required"):
        service.update_from_latest_feedback()
