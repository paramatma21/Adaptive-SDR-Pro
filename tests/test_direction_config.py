import pytest
from adaptive_sdr.hardware.config import RadioConfig


def test_defaults():
    c = RadioConfig(2.45e9, gain_db=20, antenna="RX2")
    t = c.tx_settings()
    assert (t.frequency_hz, t.sample_rate, t.gain_db) == (c.frequency_hz, c.sample_rate, c.gain_db)
    assert t.antenna is None


def test_overrides():
    c = RadioConfig(2.45e9, tx_frequency_hz=2.46e9, tx_sample_rate=8e6,
                    tx_gain_db=0, tx_bandwidth_hz=4e6, tx_antenna="TX/RX")
    t = c.tx_settings()
    assert (t.frequency_hz, t.sample_rate, t.gain_db, t.bandwidth_hz, t.antenna) == (2.46e9, 8e6, 0, 4e6, "TX/RX")
    assert c.frequency_hz == 2.45e9


@pytest.mark.parametrize("kwargs", [{"tx_frequency_hz":0}, {"tx_sample_rate":-1}, {"tx_gain_db":float("nan")}, {"tx_bandwidth_hz":0}])
def test_invalid_overrides(kwargs):
    with pytest.raises(ValueError):
        RadioConfig(2.45e9, **kwargs)
