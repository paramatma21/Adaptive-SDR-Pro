from dataclasses import replace

import numpy as np
import pytest

from adaptive_sdr.desktop.services.devices import DiscoveredDevice
from adaptive_sdr.desktop.services.radio import RadioConnectionService
from adaptive_sdr.hardware import RadioConfig


class FakeBackend:
    def __init__(self):
        self.config = None
        self.allow_tx = True
        self.rx_active = False
        self.tx_active = False

    def open(self, config):
        self.config = config

    def close(self):
        self.config = None

    def retune(self, frequency_hz, *, tx_frequency_hz=None):
        if self.rx_active or self.tx_active:
            raise RuntimeError("stream active")
        selected_tx = frequency_hz if tx_frequency_hz is None else tx_frequency_hz
        self.config = RadioConfig(
            frequency_hz=frequency_hz,
            sample_rate=self.config.sample_rate,
            gain_db=self.config.gain_db,
            channels=self.config.channels,
            serial=self.config.serial,
            tx_frequency_hz=selected_tx,
        )
        return frequency_hz

    def start_rx(self):
        self.rx_active = True

    def stop_rx(self):
        self.rx_active = False

    def start_tx(self):
        self.tx_active = True

    def stop_tx(self):
        self.tx_active = False

    def receive(self, count, timeout):
        assert self.rx_active
        return np.ones((1, count), dtype=np.complex64)


def _connected_service():
    backend = FakeBackend()
    service = RadioConnectionService(
        backend_factory=lambda: backend, allow_tx=True
    )
    config = RadioConfig(
        frequency_hz=915e6, sample_rate=4e6, gain_db=10,
        channels=(0,), serial="dynamic-selection",
    )
    service.connect(
        DiscoveredDevice("dynamic-selection", "B210", "serial=dynamic-selection"),
        config,
    )
    return service, backend


def test_spectrum_capture_retunes_temporarily_and_restores_link_frequency():
    service, backend = _connected_service()

    samples = service.capture_spectrum(920e6, sample_count=512)

    assert samples.shape == (512,)
    assert np.all(samples == 1)
    assert service.session.config.frequency_hz == 915e6
    assert backend.config.frequency_hz == 915e6
    assert not backend.rx_active
    service.disconnect()


def test_spectrum_capture_refuses_to_interrupt_an_active_link_stream():
    service, backend = _connected_service()
    service.start_rx()

    with pytest.raises(RuntimeError, match="stop the active"):
        service.capture_spectrum(920e6)

    assert service.session.config.frequency_hz == 915e6
    assert backend.rx_active
    service.disconnect()



def test_spectrum_capture_restores_independent_tx_frequency():
    service, backend = _connected_service()
    independent = replace(service.session.config, tx_frequency_hz=916e6)
    service.session.config = independent
    backend.config = independent

    service.capture_spectrum(920e6, sample_count=512)

    assert service.session.config.frequency_hz == 915e6
    assert service.session.config.tx_settings().frequency_hz == 916e6
    assert backend.config.tx_settings().frequency_hz == 916e6
    service.disconnect()
