import numpy as np
import pytest

from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.phy_session import HigherOrderRadioPHY
from adaptive_sdr.hardware.session import RadioSession
from adaptive_sdr.hardware.simulated import SimulatedBackend


@pytest.mark.parametrize("modulation", ["16QAM", "32QAM", "128QAM", "256QAM", "512QAM", "1024QAM"])
def test_higher_order_frame_radio_session_roundtrip(modulation):
    backend = SimulatedBackend(capacity=16)
    session = RadioSession(
        backend,
        RadioConfig(2.45e9, sample_rate=4e6, channels=(0,)),
        max_block=256,
    )
    phy = HigherOrderRadioPHY(session, block_samples=256)
    assert backend.config is None  # Construction must not open or transmit.

    with session:
        tx = phy.transmit(
            b"Phase 12 higher-order PHY integration",
            modulation=modulation,
            coding="ldpc",
            sequence=23,
        )
        assert tx.sample_count > 0
        assert tx.padded_sample_count >= tx.sample_count
        assert tx.padded_sample_count % 256 == 0
        assert 0 < tx.peak_scale <= 1

        frames = phy.receive(tx.sample_count, noise_variance=0.001)
        assert len(frames) == 1
        assert frames[0].header.modulation == modulation
        assert frames[0].header.sequence == 23
        assert frames[0].payload == b"Phase 12 higher-order PHY integration"


def test_separate_tx_rx_sessions_are_supported():
    tx = RadioSession(
        SimulatedBackend(),
        RadioConfig(2.45e9, sample_rate=4e6),
        max_block=512,
    )
    rx = RadioSession(
        SimulatedBackend(),
        RadioConfig(2.45e9, sample_rate=4e6),
        max_block=512,
    )
    phy = HigherOrderRadioPHY(tx_session=tx, rx_session=rx, block_samples=256)
    assert phy.tx_session is tx
    assert phy.rx_session is rx
    assert phy.session is None


@pytest.mark.parametrize("kwargs", [
    {"block_samples": 0},
    {"target_peak": 0},
    {"target_peak": 1.0},
    {"max_no_progress": 0},
])
def test_invalid_adapter_settings(kwargs):
    session = RadioSession(SimulatedBackend(), RadioConfig(2.45e9), max_block=512)
    with pytest.raises(ValueError):
        HigherOrderRadioPHY(session, **kwargs)


def test_rejects_multichannel_and_sample_rate_mismatch():
    multi = RadioSession(
        SimulatedBackend(), RadioConfig(2.45e9, channels=(0, 1)), max_block=512
    )
    with pytest.raises(ValueError):
        HigherOrderRadioPHY(multi)

    tx = RadioSession(
        SimulatedBackend(), RadioConfig(2.45e9, sample_rate=4e6), max_block=512
    )
    rx = RadioSession(
        SimulatedBackend(), RadioConfig(2.45e9, sample_rate=2e6), max_block=512
    )
    with pytest.raises(ValueError):
        HigherOrderRadioPHY(tx_session=tx, rx_session=rx)


class PartialSession:
    def __init__(self, *, data=None):
        self.config = RadioConfig(2.45e9, sample_rate=4e6)
        self.max_block = 256
        self.data = np.asarray(data if data is not None else [], dtype=np.complex64)
        self.offset = 0
        self.sent = []
        self.mode = None

    def start_tx(self):
        assert self.mode is None
        self.mode = "tx"

    def send(self, samples):
        assert self.mode == "tx"
        count = max(1, samples.shape[1] // 2)
        self.sent.append(samples[:, :count].copy())
        return count

    def stop_tx(self):
        self.mode = None

    def start_rx(self):
        assert self.mode is None
        self.mode = "rx"

    def receive(self, count):
        assert self.mode == "rx"
        available = min(37, count, len(self.data) - self.offset)
        if available <= 0:
            return np.empty((1, 0), dtype=np.complex64)
        result = self.data[self.offset:self.offset + available].reshape(1, -1).copy()
        self.offset += available
        return result

    def stop_rx(self):
        self.mode = None


def test_partial_tx_writes_and_rx_reads_preserve_frame():
    tx_session = PartialSession()
    rx_session = PartialSession()
    phy = HigherOrderRadioPHY(
        tx_session=tx_session,
        rx_session=rx_session,
        block_samples=256,
    )
    tx = phy.transmit(b"partial IO regression", "16QAM", "ldpc", sequence=91)
    transmitted = np.concatenate([block[0] for block in tx_session.sent])
    assert len(transmitted) == tx.padded_sample_count
    rx_session.data = transmitted
    frames = phy.receive(tx.sample_count, noise_variance=0.001)
    assert len(frames) == 1
    assert frames[0].payload == b"partial IO regression"
    assert frames[0].header.sequence == 91
