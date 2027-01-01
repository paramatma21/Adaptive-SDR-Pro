"""Cross-service acceptance tests for the unified desktop application."""

import pytest

from adaptive_sdr.desktop.services.devices import DeviceDiscoveryService
from adaptive_sdr.desktop.services.logging import ApplicationLoggingService
from adaptive_sdr.desktop.services.modulation import ModulationConfigService
from adaptive_sdr.desktop.services.radio import RadioConnectionService
from adaptive_sdr.desktop.services.sessions import DesktopSessionService, SessionState
from adaptive_sdr.hardware.config import RadioConfig


class FakeBackend:
    def __init__(self):
        self.calls = []

    def open(self, config):
        self.calls.append(("open", config.serial))

    def start_rx(self):
        self.calls.append(("start_rx",))

    def stop_rx(self):
        self.calls.append(("stop_rx",))

    def close(self):
        self.calls.append(("close",))


class FakeSessionResource:
    def __init__(self, calls):
        self.calls = calls

    def close(self):
        self.calls.append(("media_close",))


def test_discovery_radio_session_logging_and_ordered_shutdown_work_together():
    discovery = DeviceDiscoveryService(
        lambda: (
            "type=b200,product=B210,serial=TEST-SERIAL-A",
            "type=b200,product=B210,serial=TEST-SERIAL-A",
        )
    )
    devices = discovery.discover()
    assert len(devices) == 1
    assert devices[0].serial == "TEST-SERIAL-A"

    backend = FakeBackend()
    radio = RadioConnectionService(backend_factory=lambda: backend)
    session = DesktopSessionService(radio)
    app_log = ApplicationLoggingService()
    resource_calls = []

    connected = session.connect(
        devices[0],
        RadioConfig(frequency_hz=2.45e9, sample_rate=1e6, gain_db=20),
    )
    assert connected.state is SessionState.CONNECTED
    assert connected.session_id
    app_log.info("Radio session connected", subsystem="session",
                 session_id=connected.session_id)

    session.register_resource(FakeSessionResource(resource_calls))
    session.start_rx()
    assert session.snapshot.active_stream == "rx"
    session.stop_stream()
    session.disconnect()

    assert resource_calls == [("media_close",)]
    assert backend.calls == [
        ("open", "TEST-SERIAL-A"),
        ("start_rx",),
        ("stop_rx",),
        ("close",),
    ]
    assert session.snapshot.state is SessionState.DISCONNECTED
    record = app_log.snapshot().records[-1]
    assert record.session_id == connected.session_id
    assert record.subsystem == "session"
    app_log.close()


def test_feedback_adaptive_modulation_rejects_unaccepted_feedback_and_applies_accepted_choice():
    modulation = ModulationConfigService()
    modulation.configure(selection_mode="feedback_adaptive")

    with pytest.raises(PermissionError, match="fresh accepted receiver feedback"):
        modulation.apply_ai_decision("16QAM", receiver_feedback_accepted=False)

    selected = modulation.apply_ai_decision(
        "16QAM", receiver_feedback_accepted=True
    )
    assert selected.modulation == "16QAM"
    assert selected.selection_mode == "feedback_adaptive"


def test_failed_radio_open_never_creates_connected_desktop_session():
    class FailingBackend(FakeBackend):
        def open(self, config):
            raise OSError("simulated device-open failure")

    radio = RadioConnectionService(backend_factory=FailingBackend)
    session = DesktopSessionService(radio)

    device = DeviceDiscoveryService(
        lambda: ("type=b200,product=B210,serial=TEST-SERIAL-B",)
    ).discover()[0]

    with pytest.raises(OSError, match="simulated device-open failure"):
        session.connect(
            device,
            RadioConfig(frequency_hz=2.45e9, sample_rate=1e6, gain_db=20),
        )

    assert session.snapshot.state is SessionState.FAILED
    assert not session.snapshot.connected
    assert session.snapshot.session_id is None
    session.disconnect()
    assert session.snapshot.state is SessionState.DISCONNECTED
