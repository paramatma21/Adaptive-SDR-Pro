import pytest
from types import SimpleNamespace

from adaptive_sdr.desktop.services.ai import AIControllerService


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.closed = False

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

    def close(self):
        self.closed = True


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
    report = SimpleNamespace(session_id=b"session-identifier", sequence=1)
    received = SimpleNamespace(report=report)
    observations = iter([None, {
        "received": received, "now_ns": 123, "ber": 0.001,
        "packet_loss": 0.02, "rtt_ms": 4.0,
    }])
    service = AIControllerService(runtime, receiver_feedback_provider=lambda: next(observations))

    assert service.update_from_latest_feedback() is None
    assert service.update_from_latest_feedback() == "received-result"
    assert runtime.calls[-1] == (
        "received", received,
        {"now_ns": 123, "ber": 0.001, "packet_loss": 0.02, "rtt_ms": 4.0},
    )


def test_ai_service_rejects_incomplete_feedback_provider_data():
    runtime = FakeRuntime()
    service = AIControllerService(runtime, receiver_feedback_provider=lambda: {"ber": 0.1})
    with pytest.raises(ValueError, match="missing required"):
        service.update_from_latest_feedback()


def test_ai_service_ignores_repeated_latest_receiver_report():
    runtime = FakeRuntime()
    received = SimpleNamespace(
        report=SimpleNamespace(session_id=b"session-identifier", sequence=2)
    )
    provider = lambda: {
        "received": received, "now_ns": 200, "ber": 0.001, "packet_loss": 0.01,
    }
    service = AIControllerService(runtime, receiver_feedback_provider=provider)

    assert service.update_from_latest_feedback() == "received-result"
    assert service.update_from_latest_feedback() is None
    assert len(runtime.calls) == 1


def test_ai_service_closes_owned_runtime_when_available():
    runtime = FakeRuntime()
    service = AIControllerService(runtime)
    service.close()
    assert runtime.closed

def test_mac_adaptive_profile_service_reports_real_mac_feedback_and_tx_state():
    from pathlib import Path
    from adaptive_sdr.desktop.services.ai import MacAdaptiveProfileService
    from adaptive_sdr.desktop.services.mac import MacCommunicationService
    from adaptive_sdr.intelligence.compact_acm import CompactModel
    from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
    from adaptive_sdr.mac.runtime import MacNodeRuntime, UhdMacRuntime
    from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort

    initiator = ConnectionEndpoint(
        11, 22, ConnectionRole.INITIATOR, nonce_factory=lambda: 111
    )
    responder = ConnectionEndpoint(
        22, 11, ConnectionRole.RESPONDER, nonce_factory=lambda: 222
    )
    request = initiator.start(0)
    response = responder.on_packet(request, 1)
    confirm = initiator.on_packet(response, 2)
    ready = responder.on_packet(confirm, 3)
    initiator.on_packet(ready, 4)
    port = TddScheduledPort(TddPlan(), ConnectionRole.INITIATOR, 11, 22, initiator.limits)
    model = CompactModel.load(
        Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
    )
    node = MacNodeRuntime(initiator, port, model)

    class Runtime(UhdMacRuntime):
        def __init__(self):
            self.node = node
            self.radio_endpoint = SimpleNamespace(
                session=SimpleNamespace(hardware_time_ns=lambda: 100)
            )
            self.closed = False

        def close(self):
            self.closed = True

    runtime = Runtime()
    mac = MacCommunicationService(runtime)
    service = MacAdaptiveProfileService(mac)

    snapshot = service.update_from_latest_feedback()

    assert snapshot.active
    assert not snapshot.feedback_fresh
    assert snapshot.feedback_sequence is None
    assert snapshot.selected_modulation is None
    assert snapshot.robust_prepared == 0
    service.close()
    assert not runtime.closed
    mac.close()
    assert runtime.closed

