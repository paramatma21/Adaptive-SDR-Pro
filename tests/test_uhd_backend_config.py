from types import SimpleNamespace

import pytest

from adaptive_sdr.hardware import RadioConfig
from adaptive_sdr.hardware.uhd_backend import UHDBackend


class FakeDevice:
    def __init__(self, args):
        self.args = args

    def set_rx_rate(self, *args): pass
    def set_rx_freq(self, *args): pass
    def set_rx_gain(self, *args): pass
    def get_rx_stream(self, args): return object()


def _fake_uhd(monkeypatch, addresses):
    created = []
    usrp = SimpleNamespace(
        MultiUSRP=lambda args: created.append(FakeDevice(args)) or created[-1],
        StreamArgs=lambda cpu, otw: SimpleNamespace(channels=[]),
    )
    types = SimpleNamespace(TuneRequest=lambda value: value)
    monkeypatch.setitem(
        __import__("sys").modules, "uhd",
        SimpleNamespace(find_devices=lambda args: addresses, usrp=usrp, types=types),
    )
    return created


def _config(serial=None):
    return RadioConfig(
        frequency_hz=915e6, sample_rate=1e6, gain_db=10,
        channels=(0,), serial=serial,
    )


def test_uhd_backend_auto_selects_only_discovered_device_when_serial_is_blank(monkeypatch):
    created = _fake_uhd(monkeypatch, ["type=b200,serial=ABC123"])
    backend = UHDBackend()
    backend.open(_config())

    assert created[0].args == "type=b200,serial=ABC123"
    backend.close()


def test_uhd_backend_requires_selection_when_multiple_devices_are_discovered(monkeypatch):
    _fake_uhd(monkeypatch, ["type=b200,serial=ABC123", "type=b200,serial=DEF456"])
    backend = UHDBackend()

    with pytest.raises(ValueError, match="multiple UHD devices"):
        backend.open(_config())


def test_uhd_backend_accepts_explicit_serial_or_full_device_address(monkeypatch):
    created = _fake_uhd(monkeypatch, [])
    backend = UHDBackend()
    backend.open(_config("ABC123"))
    assert created[-1].args == "serial=ABC123"
    backend.close()

    backend = UHDBackend()
    backend.open(_config("type=b200,serial=DEF456"))
    assert created[-1].args == "type=b200,serial=DEF456"
    backend.close()
