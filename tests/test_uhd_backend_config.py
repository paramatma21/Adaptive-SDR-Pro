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



def test_uhd_backend_retune_updates_both_directions_and_rejects_active_streams():
    class TunableDevice:
        def __init__(self):
            self.rx = {}
            self.tx = {}

        def set_rx_freq(self, value, channel):
            self.rx[channel] = value

        def set_tx_freq(self, value, channel):
            self.tx[channel] = value

    backend = UHDBackend(allow_tx=True)
    backend.device = TunableDevice()
    backend.tx = object()
    backend.config = RadioConfig(
        frequency_hz=915e6, sample_rate=4e6, gain_db=10,
        channels=(0,), tx_frequency_hz=915e6,
    )

    assert backend.retune(920e6) == 920e6
    assert backend.device.rx == {0: 920e6}
    assert backend.device.tx == {0: 920e6}
    assert backend.config.frequency_hz == 920e6
    assert backend.config.tx_settings().frequency_hz == 920e6

    backend._rx_active = True
    with pytest.raises(RuntimeError, match="stream is active"):
        backend.retune(925e6)


def test_uhd_backend_retune_rolls_back_if_one_direction_fails():
    class FailingDevice:
        def __init__(self):
            self.rx = {0: 915e6}
            self.tx = {0: 915e6}
            self.fail_once = True

        def set_rx_freq(self, value, channel):
            self.rx[channel] = value

        def set_tx_freq(self, value, channel):
            if value == 920e6 and self.fail_once:
                self.fail_once = False
                raise RuntimeError("TX tune failed")
            self.tx[channel] = value

    backend = UHDBackend(allow_tx=True)
    backend.device = FailingDevice()
    backend.tx = object()
    backend.config = RadioConfig(
        frequency_hz=915e6, sample_rate=4e6, gain_db=10,
        channels=(0,), tx_frequency_hz=915e6,
    )

    with pytest.raises(RuntimeError, match="TX tune failed"):
        backend.retune(920e6)

    assert backend.device.rx == {0: 915e6}
    assert backend.device.tx == {0: 915e6}
    assert backend.config.frequency_hz == 915e6
