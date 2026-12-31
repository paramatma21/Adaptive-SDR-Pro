import pytest

from adaptive_sdr.desktop.services.devices import DiscoveredDevice
from adaptive_sdr.desktop.services.radio import RadioConnectionService
from adaptive_sdr.hardware.config import RadioConfig


class FakeBackend:
    def __init__(self, fail_open=False):
        self.fail_open = fail_open
        self.opened_config = None
        self.closed = False
        self.tx_started = False
        self.rx_started = False

    def open(self, config):
        if self.fail_open:
            raise RuntimeError("device busy")
        self.opened_config = config

    def close(self):
        self.closed = True

    def start_tx(self):
        self.tx_started = True

    def start_rx(self):
        self.rx_started = True


def device(serial="36C3FB3"):
    return DiscoveredDevice(serial, "B210", f"type=b200,serial={serial}")


def config(serial=None):
    return RadioConfig(frequency_hz=2.45e9, sample_rate=1e6, gain_db=20, serial=serial)


def test_connect_binds_selected_serial_and_configures_without_starting_streams():
    backend = FakeBackend()
    service = RadioConnectionService(backend_factory=lambda: backend)

    state = service.connect(device(), config())

    assert state.connected is True
    assert state.serial == "36C3FB3"
    assert state.config.frequency_hz == 2.45e9
    assert backend.opened_config.serial == "36C3FB3"
    assert backend.tx_started is False
    assert backend.rx_started is False


def test_connect_rejects_configuration_for_different_device():
    service = RadioConnectionService(backend_factory=FakeBackend)

    with pytest.raises(ValueError, match="does not match"):
        service.connect(device("36C3FB3"), config("36C3FE5"))

    assert service.snapshot.connected is False


def test_connect_rejects_second_active_session():
    service = RadioConnectionService(backend_factory=FakeBackend)
    service.connect(device(), config())

    with pytest.raises(RuntimeError, match="already connected"):
        service.connect(device("36C3FE5"), config())

    service.disconnect()


def test_disconnect_closes_session_and_is_idempotent():
    backend = FakeBackend()
    service = RadioConnectionService(backend_factory=lambda: backend)
    service.connect(device(), config())

    disconnected = service.disconnect()
    service.disconnect()

    assert disconnected.connected is False
    assert backend.closed is True
    assert service.snapshot.connected is False


def test_failed_open_does_not_publish_connected_state():
    backend = FakeBackend(fail_open=True)
    service = RadioConnectionService(backend_factory=lambda: backend)

    with pytest.raises(RuntimeError, match="device busy"):
        service.connect(device(), config())

    assert service.snapshot.connected is False
