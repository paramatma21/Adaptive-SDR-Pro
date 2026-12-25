from time import monotonic, sleep
import numpy as np
import pytest
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend
from adaptive_sdr.hardware.pump import StreamPump


@pytest.mark.parametrize("channels", [(0,), (0,1)])
def test_pump_loopback(channels):
    x = np.ones((len(channels), 64), dtype=np.complex64)
    with RadioSession(SimulatedBackend(), RadioConfig(2.45e9, channels=channels)) as session:
        tx = StreamPump(session, "tx", block=64).start()
        try:
            for _ in range(3):
                tx.submit(x)
            deadline = monotonic() + 3
            while tx.samples < 192 and monotonic() < deadline:
                sleep(0.005)
            assert tx.samples == 192
        finally:
            tx.close()
        rx = StreamPump(session, "rx", block=64, timeout=1).start()
        try:
            for _ in range(3):
                np.testing.assert_array_equal(rx.read(), x)
        finally:
            rx.close()


def test_invalid_pump():
    session = RadioSession(SimulatedBackend(), RadioConfig(2.45e9))
    with pytest.raises(ValueError):
        StreamPump(session, "tx", capacity=0)
