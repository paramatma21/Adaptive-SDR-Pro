import numpy as np
import pytest
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend


@pytest.mark.parametrize("channels", [(0,), (0, 1)])
def test_persistent_loopback(channels):
    config = RadioConfig(2.45e9, channels=channels)
    x = np.ones((len(channels), 1024), dtype=np.complex64) * (0.25+0.25j)
    session = RadioSession(SimulatedBackend(), config)
    with session:
        for _ in range(20):
            assert session.send(x) == 1024
            np.testing.assert_array_equal(session.receive(1024), x)
        assert session.tx_samples == session.rx_samples == 20480
    with pytest.raises(RuntimeError):
        session.receive(1024)


def test_bounded_queue():
    with RadioSession(SimulatedBackend(1), RadioConfig(2.45e9)) as session:
        x = np.zeros((1, 8), dtype=np.complex64)
        assert session.send(x) == 8
        assert session.send(x, timeout=0) == 0
        assert session.short_writes == 1
        assert session.receive(8).shape == (1, 8)
        assert session.receive(8, timeout=0).shape == (1, 0)


def test_invalid_config_and_block():
    with pytest.raises(ValueError):
        RadioConfig(0)
    with pytest.raises(ValueError):
        RadioConfig(2.45e9, channels=(0, 0))
    with RadioSession(SimulatedBackend(), RadioConfig(2.45e9), max_block=8) as session:
        with pytest.raises(ValueError):
            session.send(np.zeros((1, 9)))
        with pytest.raises(ValueError):
            session.send(np.array([[np.nan]]))
