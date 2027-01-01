import pytest

from adaptive_sdr.desktop.services.sessions import (
    DesktopSessionService,
    SessionState,
)
from adaptive_sdr.desktop.services.devices import DiscoveredDevice
from adaptive_sdr.hardware.config import RadioConfig


def device(serial="TEST-DEVICE-A"):
    return DiscoveredDevice(serial, "B210", f"type=b200,serial={serial}")


def config(serial=None):
    return RadioConfig(frequency_hz=2.45e9, sample_rate=1e6, gain_db=20, serial=serial)


class FakeRadio:
    def __init__(self, fail_connect=False):
        self.connected = False
        self.stream = None
        self.calls = []
        self.fail_connect = fail_connect

    def connect(self, selected, radio_config):
        self.calls.append(("connect", selected.serial))
        if self.fail_connect:
            raise OSError("radio unavailable")
        if radio_config.serial not in (None, selected.serial):
            raise ValueError("radio configuration serial mismatch")
        self.connected = True
        return type("RadioState", (), {"connected": True, "serial": selected.serial})()

    def start_tx(self):
        if not self.connected or self.stream is not None:
            raise RuntimeError("radio cannot start TX")
        self.stream = "tx"
        self.calls.append(("start_tx",))

    def start_rx(self):
        if not self.connected or self.stream is not None:
            raise RuntimeError("radio cannot start RX")
        self.stream = "rx"
        self.calls.append(("start_rx",))

    def stop_tx(self):
        self.calls.append(("stop_tx",))
        self.stream = None

    def stop_rx(self):
        self.calls.append(("stop_rx",))
        self.stream = None

    def disconnect(self):
        self.calls.append(("disconnect",))
        self.connected = False
        self.stream = None


class Resource:
    def __init__(self, name, calls, fail=False):
        self.name = name
        self.calls = calls
        self.fail = fail

    def close(self):
        self.calls.append(self.name)
        if self.fail:
            raise OSError(f"{self.name} close failed")


def make_service():
    radio = FakeRadio()
    return DesktopSessionService(radio), radio


def test_starts_disconnected_and_connect_creates_session():
    service, radio = make_service()
    initial = service.snapshot
    assert initial.state is SessionState.DISCONNECTED
    assert initial.session_id is None
    connected = service.connect(device(), config())
    assert connected.state is SessionState.CONNECTED
    assert connected.connected
    assert connected.device_serial == "TEST-DEVICE-A"
    assert connected.session_id
    assert radio.stream is None


def test_rejects_second_connection_while_session_is_active():
    service, _ = make_service()
    service.connect(device(), config())
    with pytest.raises(RuntimeError, match="disconnect or recover"):
        service.connect(device("TEST-DEVICE-B"), config())


def test_failed_radio_connection_is_not_reported_as_connected():
    radio = FakeRadio(fail_connect=True)
    service = DesktopSessionService(radio)
    with pytest.raises(OSError, match="radio unavailable"):
        service.connect(device(), config())
    assert service.snapshot.state is SessionState.FAILED
    assert not service.snapshot.connected
    assert service.snapshot.session_id is None
    assert ("disconnect",) in radio.calls


def test_tx_and_rx_are_explicit_and_mutually_exclusive():
    service, radio = make_service()
    service.connect(device(), config())
    assert service.start_tx().active_stream == "tx"
    with pytest.raises(RuntimeError, match="already active"):
        service.start_rx()
    assert service.stop_stream().active_stream is None
    assert service.start_rx().active_stream == "rx"
    assert service.stop_stream().active_stream is None
    assert radio.calls[-4:] == [("start_tx",), ("stop_tx",), ("start_rx",), ("stop_rx",)]


def test_registers_resources_only_for_connected_session_and_closes_lifo():
    service, _ = make_service()
    calls = []
    first, second = Resource("first", calls), Resource("second", calls)
    with pytest.raises(RuntimeError, match="not connected"):
        service.register_resource(first)
    service.connect(device(), config())
    service.register_resource(first)
    service.register_resource(second)
    with pytest.raises(ValueError, match="already registered"):
        service.register_resource(first)
    service.disconnect()
    assert calls == ["second", "first"]


def test_disconnect_stops_active_stream_before_resources_and_radio():
    service, radio = make_service()
    service.connect(device(), config())
    calls = []
    service.register_resource(Resource("media-close", calls))
    service.start_rx()
    service.disconnect()
    assert calls == ["media-close"]
    assert radio.calls[-3:] == [("start_rx",), ("stop_rx",), ("disconnect",)]
    assert service.snapshot.state is SessionState.DISCONNECTED
    assert service.snapshot.session_id is None


def test_disconnect_is_idempotent():
    service, radio = make_service()
    service.connect(device(), config())
    service.disconnect()
    calls_after_first = list(radio.calls)
    service.disconnect()
    assert radio.calls == calls_after_first
    assert service.snapshot.state is SessionState.DISCONNECTED


def test_shutdown_attempts_all_cleanup_even_when_resource_close_fails():
    service, radio = make_service()
    calls = []
    service.connect(device(), config())
    service.register_resource(Resource("first", calls, fail=True))
    service.register_resource(Resource("second", calls))
    with pytest.raises(RuntimeError, match="shutdown encountered 1 error"):
        service.disconnect()
    assert calls == ["second", "first"]
    assert ("disconnect",) in radio.calls
    assert service.snapshot.state is SessionState.FAILED
    assert not service.snapshot.connected


def test_can_reconnect_after_clean_disconnect_with_new_session_id():
    service, _ = make_service()
    first = service.connect(device(), config()).session_id
    service.disconnect()
    second = service.connect(device("TEST-DEVICE-B"), config()).session_id
    assert second != first
    assert service.snapshot.device_serial == "TEST-DEVICE-B"


def test_close_is_safe_when_already_disconnected():
    service, _ = make_service()
    service.close()
    service.close()
    assert service.snapshot.state is SessionState.DISCONNECTED


def test_failed_session_must_be_recovered_before_reconnect():
    radio = FakeRadio(fail_connect=True)
    service = DesktopSessionService(radio)
    with pytest.raises(OSError):
        service.connect(device(), config())
    with pytest.raises(RuntimeError, match="disconnect or recover"):
        service.connect(device(), config())
    radio.fail_connect = False
    service.disconnect()
    assert service.connect(device(), config()).connected


def test_close_resources_releases_dependents_before_mac_and_keeps_radio_connected():
    service, radio = make_service()
    calls = []
    service.connect(device(), config())
    # Registration follows dependency order: MAC first, then adapters.
    service.register_resource(Resource("mac", calls))
    service.register_resource(Resource("transfer", calls))
    service.register_resource(Resource("voice", calls))
    service.register_resource(Resource("video-transport", calls))
    service.register_resource(Resource("video-service", calls))
    service.register_resource(Resource("cognitive", calls))

    service.close_resources()

    assert calls == [
        "cognitive", "video-service", "video-transport",
        "voice", "transfer", "mac",
    ]
    assert radio.connected is True
    assert service.snapshot.connected is True

    # A fresh peer session can register new resources after stopping the MAC.
    service.register_resource(Resource("next-mac", calls))
    service.disconnect()
    assert calls[-1] == "next-mac"
    assert radio.connected is False


def test_close_resources_attempts_all_closes_and_retains_radio_on_failure():
    service, radio = make_service()
    calls = []
    service.connect(device(), config())
    service.register_resource(Resource("mac", calls))
    service.register_resource(Resource("adapter", calls, fail=True))
    service.register_resource(Resource("dependent", calls))

    with pytest.raises(RuntimeError, match="resource shutdown encountered 1 error"):
        service.close_resources()

    assert calls == ["dependent", "adapter", "mac"]
    assert radio.connected is True
    assert service.snapshot.connected is True
    # The registry was cleared, so disconnect does not close resources twice.
    service.disconnect()
    assert calls == ["dependent", "adapter", "mac"]


def test_close_resources_still_releases_peer_after_radio_session_enters_failed_state():
    class FailingStopRadio(FakeRadio):
        fail_stop = True

        def stop_rx(self):
            self.calls.append(("stop_rx",))
            if self.fail_stop:
                raise OSError("simulated RX stop failure")
            self.stream = None

    radio = FailingStopRadio()
    service = DesktopSessionService(radio)
    calls = []
    service.connect(device(), config())
    service.register_resource(Resource("peer-mac", calls))
    service.start_rx()

    with pytest.raises(OSError, match="RX stop failure"):
        service.stop_stream()
    assert service.snapshot.state is SessionState.FAILED

    service.close_resources()
    assert calls == ["peer-mac"]
    assert radio.connected is True

    radio.fail_stop = False
    service.disconnect()
    assert radio.connected is False
