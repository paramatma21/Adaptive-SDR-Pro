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
