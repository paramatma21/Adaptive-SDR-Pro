import numpy as np
import pytest
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend
from adaptive_sdr.hardware.pump import StreamPump


def test_graceful_drain():
    with RadioSession(SimulatedBackend(), RadioConfig(2.45e9)) as session:
        pump = StreamPump(session, "tx", block=64).start()
        blocks = [np.full((1,64), i, dtype=np.complex64) for i in range(4)]
        try:
            for block in blocks:
                pump.submit(block)
        finally:
            pump.close()
        assert pump.samples == 256
        with pytest.raises(RuntimeError):
            pump.submit(blocks[0])
        for block in blocks:
            np.testing.assert_array_equal(session.receive(64), block)
