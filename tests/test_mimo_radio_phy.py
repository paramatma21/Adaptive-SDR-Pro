import numpy as np
import pytest

from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.mimo_phy_session import MIMORadioPHY


class FakeSession:
    def __init__(self, channels=(0, 1), max_block=8, reads=None, write_limit=3):
        self.config = RadioConfig(2.45e9, sample_rate=1e6, channels=channels)
        self.max_block = max_block
        self.reads = list(reads or [])
        self.write_limit = write_limit
        self.sent = []
        self.started_tx = self.started_rx = False
        self.tx_stops = self.rx_stops = 0

    def start_tx(self):
        assert not self.started_tx
        self.started_tx = True

    def stop_tx(self):
        self.started_tx = False
        self.tx_stops += 1

    def send(self, x):
        assert self.started_tx
        n = min(self.write_limit, x.shape[1])
        self.sent.append(x[:, :n].copy())
        return n

    def start_rx(self):
        assert not self.started_rx
        self.started_rx = True

    def stop_rx(self):
        self.started_rx = False
        self.rx_stops += 1

    def receive(self, count):
        assert self.started_rx
        if not self.reads:
            return np.empty((2, 0), dtype=np.complex64)
        x = self.reads.pop(0)
        if x.shape[1] > count:
            self.reads.insert(0, x[:, count:])
            x = x[:, :count]
        return x.copy()


def make_phy(tx=None, rx=None):
    return MIMORadioPHY(tx or FakeSession(), rx or FakeSession(),
                        block_samples=4, max_no_progress=3)


def test_two_channel_tx_handles_short_writes_without_loss():
    tx = FakeSession(write_limit=2)
    phy = make_phy(tx=tx)
    data = np.arange(18).reshape(2, 9).astype(np.complex64)
    assert phy.transmit(data) == 9
    np.testing.assert_array_equal(np.concatenate(tx.sent, axis=1), data)
    assert tx.tx_stops == 1 and not tx.started_tx


def test_two_channel_rx_handles_partial_reads():
    expected = np.arange(14).reshape(2, 7).astype(np.complex64)
    rx = FakeSession(reads=[expected[:, :2], expected[:, 2:5], expected[:, 5:]])
    phy = make_phy(rx=rx)
    np.testing.assert_array_equal(phy.capture(7), expected)
    assert rx.rx_stops == 1 and not rx.started_rx


def test_two_channel_spatial_detection_round_trip():
    rng = np.random.default_rng(1313)
    h = np.array([[1+0.1j, 0.2-0.1j], [-0.1+0.05j, 0.9-0.2j]])
    tx = rng.choice([-1, 1], (2, 32)).astype(complex)
    phy = make_phy()
    received = phy.spatial_channel(tx, h)
    np.testing.assert_allclose(phy.detect(received, h, method="zf"), tx, atol=1e-6)


def test_two_channel_alamouti_round_trip():
    symbols = np.array([1+1j, -1+1j, -1-1j, 1-1j])
    h = np.array([[1+0.2j, 0.1-0.1j], [-0.2+0.1j, 0.8-0.2j]])
    phy = make_phy()
    encoded = np.column_stack((symbols[0::2], -np.conj(symbols[1::2]),
                               symbols[1::2], np.conj(symbols[0::2])))
    encoded = np.array([[symbols[0], -np.conj(symbols[1]), symbols[2], -np.conj(symbols[3])],
                        [symbols[1], np.conj(symbols[0]), symbols[3], np.conj(symbols[2])]])
    np.testing.assert_allclose(phy.decode_diversity(h @ encoded, h), symbols, atol=1e-6)


@pytest.mark.parametrize("channels", [(0,), (1,), (0, 0), (0, 1, 2)])
def test_requires_exactly_two_unique_b210_channels(channels):
    with pytest.raises(ValueError):
        make_phy(tx=FakeSession(channels=channels))


def test_rejects_sample_rate_mismatch():
    tx, rx = FakeSession(), FakeSession()
    rx.config = RadioConfig(2.45e9, sample_rate=2e6, channels=(0, 1))
    with pytest.raises(ValueError, match="sample rates"):
        make_phy(tx=tx, rx=rx)


def test_no_progress_is_bounded():
    rx = FakeSession(reads=[])
    phy = make_phy(rx=rx)
    with pytest.raises(TimeoutError, match="no progress"):
        phy.capture(2)
    assert rx.rx_stops == 1


def test_measurement_helpers():
    assert MIMORadioPHY.measure_throughput(1000, 2) == 500
    assert MIMORadioPHY.measure_ber([0, 1], [0, 0]) == 0.5
    assert MIMORadioPHY.measure_per(20, 2) == 0.1
