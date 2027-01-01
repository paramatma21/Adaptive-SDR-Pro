from threading import Event
from types import SimpleNamespace
import time

import pytest

from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.runtime import UhdMacRuntime


class FakeNode:
    def __init__(self):
        self.requests = []

    def submit(self, request, now_ns):
        self.requests.append((request, now_ns))
        return SimpleNamespace(accepted=True, disposition=SimpleNamespace(value="accepted"))


class FakeSession:
    def hardware_time_ns(self):
        return 1234


class FakeRuntime(UhdMacRuntime):
    def __init__(self, *, fail=False):
        self.node = FakeNode()
        self.radio_endpoint = SimpleNamespace(session=FakeSession())
        self.closed = False
        self.fail = fail
        self.serviced = Event()
        self._sent = False

    def service_once(self):
        if self.fail:
            raise RuntimeError("test transport failure")
        self.serviced.set()
        if not self._sent:
            self._sent = True
            indication = SimpleNamespace(stream_id=1, payload=b"received", received_ns=1235)
            return {"transmitted": False, "delivered": (indication,)}
        return {"transmitted": False, "delivered": ()}

    def close(self):
        self.closed = True


def test_desktop_mac_service_submits_and_delivers_application_sdus():
    runtime = FakeRuntime()
    service = MacCommunicationService(runtime)
    service.start()

    accepted = service.submit(
        b"outbound", stream_id=1, policy=DeliveryPolicy.RELIABLE
    )
    assert accepted.accepted
    assert runtime.node.requests[0][0].payload == b"outbound"
    assert runtime.node.requests[0][0].submitted_ns == 1234
    assert runtime.serviced.wait(1.0)

    deadline = time.monotonic() + 1.0
    deliveries = ()
    while time.monotonic() < deadline and not deliveries:
        deliveries = service.receive_deliveries()
        time.sleep(0.005)
    assert len(deliveries) == 1
    assert deliveries[0].payload == b"received"
    snapshot = service.snapshot()
    assert snapshot.submitted_sdus == 1
    assert snapshot.delivered_sdus == 1
    assert snapshot.errors == 0
    service.close()
    assert runtime.closed


def test_desktop_mac_service_fails_closed_when_packet_pump_errors():
    runtime = FakeRuntime(fail=True)
    service = MacCommunicationService(runtime)
    service.start()

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and service.snapshot().errors == 0:
        time.sleep(0.005)
    snapshot = service.snapshot()
    assert not snapshot.active
    assert snapshot.errors == 1
    assert "test transport failure" in snapshot.last_error
    with pytest.raises(RuntimeError, match="not running"):
        service.submit(b"blocked", stream_id=1)
    service.close()
    assert runtime.closed
