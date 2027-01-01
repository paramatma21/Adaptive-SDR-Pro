from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_sdr.hardware.burst_transport import UhdBurstTransport


class FakeSession:
    def __init__(self, *, clock, max_block=4):
        self.config = SimpleNamespace(channels=(0,))
        self.max_block = max_block
        self.clock = clock
        self.tx_active = False
        self.rx_active = False
        self.sent = []
        self.timed_tx = []
        self.timed_rx = []
        self.rx_index = 0
        self.receive_data = np.arange(8, dtype=np.float32).astype(np.complex64)

    def start_tx(self):
        assert not self.tx_active
        self.tx_active = True

    def stop_tx(self):
        self.tx_active = False

    def send(self, samples, timeout=0.1):
        assert self.tx_active
        count = min(2, samples.shape[1])
        self.sent.append(samples[:, :count].copy())
        self.clock["now"] += count * 1000
        return count

    def send_at(self, samples, device_time_s, timeout=0.1):
        assert self.tx_active
        count = min(2, samples.shape[1])
        self.timed_tx.append((device_time_s, samples[:, :count].copy()))
        return count

    def start_rx(self):
        assert not self.rx_active
        self.rx_active = True

    def stop_rx(self):
        self.rx_active = False

    def receive_at(self, count, device_time_s, timeout=0.1):
        assert not self.rx_active and not self.tx_active
        count = min(2, count)
        block = self.receive_data[self.rx_index:self.rx_index + count].reshape(1, -1)
        self.rx_index += count
        self.timed_rx.append((device_time_s, block.copy()))
        return block

    def receive(self, count, timeout=0.1):
        assert self.rx_active
        offset = sum(block.shape[1] for block in self.sent)  # not used by RX assertions
        count = min(2, count)
        start = self.receive_data.size - 8
        block = self.receive_data[start:start + count].reshape(1, -1)
        self.clock["now"] += count * 1000
        return block


def _reservation():
    return SimpleNamespace(
        start_ns=1_000_000, end_ns=1_100_000,
        sample_count=8, sample_rate_hz=1e6,
    )


def test_timed_uhd_transport_sends_bounded_partial_writes_and_stops_stream():
    clock = {"now": 900_000}
    session = FakeSession(clock=clock)
    transport = UhdBurstTransport(
        session, clock_ns=lambda: clock["now"],
        wait_until_ns=lambda target: clock.update(now=target),
    )
    iq = np.ones(8, dtype=np.complex64)

    report = transport.send_burst(iq, _reservation())

    assert report["samples_sent"] == 8
    assert report["actual_start_ns"] == 1_000_000
    assert not session.tx_active
    assert sum(block.shape[1] for block in session.sent) == 8


def test_timed_uhd_transport_rejects_late_tx_before_opening_stream():
    clock = {"now": 1_000_001}
    session = FakeSession(clock=clock)
    transport = UhdBurstTransport(session, clock_ns=lambda: clock["now"])

    with pytest.raises(TimeoutError, match="already passed"):
        transport.send_burst(np.ones(8, dtype=np.complex64), _reservation())
    assert not session.tx_active


def test_timed_uhd_transport_rejects_burst_that_cannot_fit_slot():
    clock = {"now": 900_000}
    session = FakeSession(clock=clock)
    transport = UhdBurstTransport(
        session, clock_ns=lambda: clock["now"],
        wait_until_ns=lambda target: clock.update(now=target),
    )
    reservation = SimpleNamespace(
        start_ns=1_000_000, end_ns=1_001_000,
        sample_count=8, sample_rate_hz=1e6,
    )

    with pytest.raises(ValueError, match="cannot fit"):
        transport.send_burst(np.ones(8, dtype=np.complex64), reservation)
    assert not session.tx_active


def test_timed_uhd_transport_receives_exact_sample_count_and_stops_stream():
    clock = {"now": 900_000}
    session = FakeSession(clock=clock)
    chunks = iter((np.array([[1, 2]], dtype=np.complex64),
                   np.array([[3, 4]], dtype=np.complex64),
                   np.array([[5, 6]], dtype=np.complex64),
                   np.array([[7, 8]], dtype=np.complex64)))
    session.receive = lambda count, timeout=0.1: (
        clock.update(now=clock["now"] + 2_000) or next(chunks)
    )
    transport = UhdBurstTransport(
        session, clock_ns=lambda: clock["now"],
        wait_until_ns=lambda target: clock.update(now=target),
    )

    samples, report = transport.receive_burst(_reservation())

    assert samples.tolist() == [[1+0j, 2+0j, 3+0j, 4+0j, 5+0j, 6+0j, 7+0j, 8+0j]]
    assert report["samples_received"] == 8
    assert not session.rx_active


def test_timed_tx_uses_uhd_device_time_for_every_partial_write():
    clock = {"now": 900_000}
    session = FakeSession(clock=clock)
    transport = UhdBurstTransport(session, clock_ns=lambda: clock["now"])

    report = transport.send_burst_at(
        np.ones(8, dtype=np.complex64), _reservation(), device_time_s=12.5
    )

    assert report["hardware_timed"] is True
    assert report["samples_sent"] == 8
    assert [round(item[0], 6) for item in session.timed_tx] == [
        12.5, 12.500002, 12.500004, 12.500006
    ]
    assert not session.tx_active


def test_timed_rx_uses_uhd_device_time_and_collects_exact_sample_count():
    clock = {"now": 900_000}
    session = FakeSession(clock=clock)
    transport = UhdBurstTransport(session, clock_ns=lambda: clock["now"])

    samples, report = transport.receive_burst_at(
        _reservation(), device_time_s=23.0
    )

    assert report["hardware_timed"] is True
    assert report["samples_received"] == 8
    assert samples.shape == (1, 8)
    assert [round(item[0], 6) for item in session.timed_rx] == [
        23.0, 23.000002, 23.000004, 23.000006
    ]
