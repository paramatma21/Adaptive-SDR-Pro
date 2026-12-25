import pytest
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.hardware.uhd_backend import UHDBackend


class FakeDevice:
    def __getattr__(self, name):
        direction, field = name.removeprefix("get_").split("_", 1)
        values = {"freq": 2.45e9, "rate": 4e6, "gain": 20,
                  "bandwidth": 3e6, "antenna": "RX2" if direction == "rx" else "TX/RX"}
        return lambda channel: values[field]


def test_rx_readback():
    b = UHDBackend()
    b.config = RadioConfig(2.45e9, channels=(0,1))
    b.device = FakeDevice()
    actual = b.readback()
    assert set(actual) == {"rx"}
    assert set(actual["rx"]) == {0,1}
    assert actual["rx"][1]["bandwidth_hz"] == 3e6


def test_tx_readback():
    b = UHDBackend(allow_tx=True)
    b.config = RadioConfig(2.45e9)
    b.device = FakeDevice()
    b.tx = object()
    assert b.readback()["tx"][0]["antenna"] == "TX/RX"


def test_closed_readback():
    with pytest.raises(RuntimeError):
        UHDBackend().readback()
