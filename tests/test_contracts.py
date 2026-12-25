import importlib
import pytest
from adaptive_sdr.contracts import LinkTelemetry, StreamStatus
from adaptive_sdr.metrics import goodput_bps, error_rate


@pytest.mark.parametrize('name', ['hardware','phy','mac','intelligence','multimedia','cognitive_radio','networking','security','gui'])
def test_subsystem_import(name):
    importlib.import_module('adaptive_sdr.' + name)


def test_telemetry():
    assert LinkTelemetry(0, 15.0, 0.1, 1000).packet_error_rate == 0.1
    with pytest.raises(ValueError):
        LinkTelemetry(0, 15.0, 1.1, 1000)
    with pytest.raises(ValueError):
        LinkTelemetry(0, float('nan'), 0, 0)


def test_stream_status():
    assert not StreamStatus().running
    with pytest.raises(ValueError):
        StreamStatus(overflows=-1)


def test_metrics():
    assert goodput_bps(1000, 2) == 4000
    assert error_rate(1, 10) == 0.1
    with pytest.raises(ValueError):
        goodput_bps(1, 0)
    with pytest.raises(ValueError):
        error_rate(2, 1)
