import numpy as np
import pytest

from adaptive_sdr.desktop.services.devices import DiscoveredDevice
from adaptive_sdr.desktop.services.radio import RadioConnectionService
from adaptive_sdr.hardware.config import RadioConfig


class FakeBackend:
    def __init__(self):
        self.tx = False
        self.rx = False
        self.closed = False

    def open(self, config):
        self.config = config

    def start_tx(self):
        self.tx = True

    def stop_tx(self):
        self.tx = False

    def start_rx(self):
        self.rx = True

    def stop_rx(self):
        self.rx = False

    def send(self, samples, timeout):
        assert self.tx
        return samples.shape[1]

    def receive(self, count, timeout):
        assert self.rx
        return np.zeros((1, count), dtype=np.complex64)

    def close(self):
        self.closed = True
        self.tx = self.rx = False


def make_service():
    backend = FakeBackend()
    service = RadioConnectionService(backend_factory=lambda: backend, allow_tx=True)
    device = DiscoveredDevice("36C3FB3", "B210", "type=b200,serial=36C3FB3")
    config = RadioConfig(frequency_hz=2.45e9, sample_rate=1e6)
    service.connect(device, config)
    return service, backend


def test_tx_requires_explicit_start_and_sends_iq():
    service, backend = make_service()
    samples = np.ones((1, 32), dtype=np.complex64)
    with pytest.raises(RuntimeError, match="TX stream is not active"):
        service.send(samples)
    service.start_tx()
    assert service.send(samples) == 32
    service.stop_tx()
    assert backend.tx is False
    service.disconnect()


def test_rx_requires_explicit_start_and_receives_iq():
    service, backend = make_service()
    with pytest.raises(RuntimeError, match="RX stream is not active"):
        service.receive(32)
    service.start_rx()
    samples = service.receive(32)
    assert samples.shape == (1, 32)
    assert samples.dtype == np.complex64
    service.stop_rx()
    assert backend.rx is False
    service.disconnect()


def test_tx_and_rx_cannot_run_simultaneously():
    service, _ = make_service()
    service.start_tx()
    with pytest.raises(RuntimeError, match="already active"):
        service.start_rx()
    service.stop_tx()
    service.disconnect()


def test_disconnect_closes_active_stream_session():
    service, backend = make_service()
    service.start_rx()
    service.disconnect()
    assert backend.closed is True
    assert service.snapshot.connected is False
