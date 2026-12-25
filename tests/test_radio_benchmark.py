import pytest
from adaptive_sdr.hardware.benchmark import benchmark


@pytest.mark.parametrize("channels", [1, 2])
def test_benchmark(channels):
    result = benchmark(128, 4, channels)
    assert result["channels"] == channels
    assert result["backend"] == "software_loopback"
    assert result["verified_iq_bytes_per_second"] > 0
    assert result["roundtrip_ms_p95"] >= result["roundtrip_ms_p50"]
