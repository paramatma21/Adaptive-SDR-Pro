import numpy as np
import pytest
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend
from adaptive_sdr.hardware.worker import RadioWorker


def test_worker_stream_lifecycle():
    session = RadioSession(SimulatedBackend(), RadioConfig(2.45e9))
    x = np.ones((1, 16), dtype=np.complex64)
    with RadioWorker(session) as worker:
        worker.start_tx().result(timeout=2)
        for _ in range(3):
            assert worker.send(x).result(timeout=2) == 16
        with pytest.raises(RuntimeError):
            worker.start_rx().result(timeout=2)
        worker.stop_tx().result(timeout=2)
        worker.start_rx().result(timeout=2)
        with pytest.raises(RuntimeError):
            worker.send(x).result(timeout=2)
        for _ in range(3):
            np.testing.assert_array_equal(worker.receive(16).result(timeout=2), x)
        worker.stop_rx().result(timeout=2)


def test_close_active_stream():
    backend = SimulatedBackend()
    with RadioSession(backend, RadioConfig(2.45e9)) as session:
        session.start_rx()
    with session:
        session.start_tx()
        session.stop_tx()
