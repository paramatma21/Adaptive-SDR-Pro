import time

import numpy as np

from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.pump import StreamPump
from adaptive_sdr.hardware.session import RadioSession


class RecordingBackend:
    def __init__(self):
        self.config = None
        self.sent = []
        self.mode = None

    def open(self, config):
        self.config = config

    def start_tx(self):
        self.mode = "tx"

    def stop_tx(self):
        self.mode = None

    def send(self, samples, timeout=0.1):
        assert self.mode == "tx"
        self.sent.append(samples.copy())
        return samples.shape[1]

    def close(self):
        self.config = None
        self.mode = None


def test_tx_pump_reuses_fixed_buffer_pool_and_preserves_submit_ownership():
    backend = RecordingBackend()
    session = RadioSession(backend, RadioConfig(2.45e9)).open()
    pump = StreamPump(session, "tx", block=64, capacity=2).start()
    pool_ids = tuple(id(buffer) for buffer in pump._tx_buffers)
    source = np.full((1, 64), 0.25 + 0.5j, dtype=np.complex64)
    expected = source.copy()

    try:
        for index in range(20):
            source.fill(index + 0.25j)
            expected.fill(index + 0.25j)
            pump.submit(source)
            deadline = time.monotonic() + 2
            while pump.samples < (index + 1) * 64 and time.monotonic() < deadline:
                time.sleep(0.001)
            assert pump.samples == (index + 1) * 64
            np.testing.assert_array_equal(backend.sent[-1], expected)
            assert tuple(id(buffer) for buffer in pump._tx_buffers) == pool_ids
    finally:
        pump.close()
        session.close()

    assert pump.tx_buffer_count == 3
    assert pump.tx_blocks_submitted == 20
    assert len(backend.sent) == 20


def test_rx_pump_does_not_allocate_tx_buffer_pool():
    backend = RecordingBackend()
    session = RadioSession(backend, RadioConfig(2.45e9))
    pump = StreamPump(session, "rx", block=64, capacity=2)
    assert pump.tx_buffer_count == 0
    assert pump._tx_buffers == []
