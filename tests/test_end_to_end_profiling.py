import time
import tracemalloc

import pytest

from adaptive_sdr.multimedia.profiling import profile_callable


def test_profile_callable_returns_result_and_measurements():
    def workload(count):
        values = [index * 2 for index in range(count)]
        time.sleep(0.001)
        return sum(values)

    report = profile_callable(workload, 100, top_functions=5)
    assert report["result"] == 9900
    assert report["wall_time_seconds"] > 0
    assert report["process_cpu_seconds"] >= 0
    assert report["cpu_to_wall_ratio"] >= 0
    assert report["tracemalloc_current_bytes"] >= 0
    assert report["tracemalloc_peak_bytes"] >= report["tracemalloc_current_bytes"]
    assert report["profiled_function_count"] > 0
    assert 1 <= len(report["top_functions"]) <= 5
    assert report["top_functions"][0]["cumulative_seconds"] >= 0


def test_profile_callable_propagates_operation_exception():
    def fail():
        raise LookupError("operation failed")

    with pytest.raises(LookupError, match="operation failed"):
        profile_callable(fail)
    assert not tracemalloc.is_tracing()


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_profile_callable_rejects_invalid_top_functions(value):
    with pytest.raises(ValueError):
        profile_callable(lambda: None, top_functions=value)


def test_profile_callable_rejects_non_callable():
    with pytest.raises(TypeError):
        profile_callable(None)


def test_profile_callable_does_not_take_over_existing_tracemalloc():
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="already active"):
            profile_callable(lambda: 1)
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
