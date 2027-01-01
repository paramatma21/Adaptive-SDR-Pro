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


def device(serial="TEST-SERIAL-A"):
    return DiscoveredDevice(serial, "B210", f"type=b200,serial={serial}")


def config(serial=None):
    return RadioConfig(frequency_hz=2.45e9, sample_rate=1e6, gain_db=20, serial=serial)


def test_connect_binds_selected_serial_and_configures_without_starting_streams():
    backend = FakeBackend()
    service = RadioConnectionService(backend_factory=lambda: backend)

    state = service.connect(device(), config())

    assert state.connected is True
    assert state.serial == "TEST-SERIAL-A"
    assert state.config.frequency_hz == 2.45e9
    assert backend.opened_config.serial == "TEST-SERIAL-A"
    assert backend.tx_started is False
    assert backend.rx_started is False


def test_connect_rejects_configuration_for_different_device():
    service = RadioConnectionService(backend_factory=FakeBackend)

    with pytest.raises(ValueError, match="does not match"):
        service.connect(device("TEST-SERIAL-A"), config("TEST-SERIAL-B"))

    assert service.snapshot.connected is False


def test_connect_rejects_second_active_session():
    service = RadioConnectionService(backend_factory=FakeBackend)
    service.connect(device(), config())

    with pytest.raises(RuntimeError, match="already connected"):
        service.connect(device("TEST-SERIAL-B"), config())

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

def test_partial_dual_channel_retune_failure_restores_both_original_frequencies():
    class RetuneBackend(FakeBackend):
        def __init__(self):
            super().__init__()
            self.rx_frequency = None
            self.tx_frequency = None

        def open(self, radio_config):
            super().open(radio_config)
            self.rx_frequency = radio_config.frequency_hz
            self.tx_frequency = radio_config.tx_settings().frequency_hz

        def retune(self, frequency_hz, *, tx_frequency_hz=None):
            self.rx_frequency = frequency_hz
            if tx_frequency_hz == 2.47e9:
                raise RuntimeError("TX tune failed after RX moved")
            self.tx_frequency = frequency_hz if tx_frequency_hz is None else tx_frequency_hz
            return frequency_hz

    backend = RetuneBackend()
    service = RadioConnectionService(backend_factory=lambda: backend)
    service.connect(device(), config())

    with pytest.raises(RuntimeError, match="TX tune failed"):
        service.retune(2.46e9, tx_frequency_hz=2.47e9)

    assert backend.rx_frequency == 2.45e9
    assert backend.tx_frequency == 2.45e9
    assert service.snapshot.config.frequency_hz == 2.45e9
    assert service.snapshot.config.tx_settings().frequency_hz == 2.45e9
    service.disconnect()

def test_stream_active_reports_standalone_stream_lifecycle():
    class StreamBackend(FakeBackend):
        def stop_rx(self):
            self.rx_started = False

    backend = StreamBackend()
    service = RadioConnectionService(backend_factory=lambda: backend)
    service.connect(device(), config())

    assert service.stream_active is False
    service.start_rx()
    assert service.stream_active is True
    service.stop_rx()
    assert service.stream_active is False
    service.disconnect()
\n