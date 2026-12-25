import numpy as np
import pytest
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend
from adaptive_sdr.hardware.worker import RadioWorker


def test_worker_loopback():
    session = RadioSession(SimulatedBackend(), RadioConfig(2.45e9))
    x = np.ones((1, 1024), dtype=np.complex64)
    with RadioWorker(session) as worker:
        for _ in range(20):
            assert worker.send(x).result(timeout=2) == 1024
            np.testing.assert_array_equal(worker.receive(1024).result(timeout=2), x)
    with pytest.raises(RuntimeError):
        worker.receive(1024)


def test_worker_error_propagation():
    session = RadioSession(SimulatedBackend(), RadioConfig(2.45e9))
    with RadioWorker(session) as worker:
        with pytest.raises(ValueError):
            worker.receive(0).result(timeout=2)
        assert worker.receive(8, timeout=0).result(timeout=2).shape == (1, 0)
