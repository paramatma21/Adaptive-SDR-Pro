"""End-to-end wall-time, CPU-time, memory and cProfile measurements."""
from __future__ import annotations

import cProfile
import math
import pstats
import time
import tracemalloc
from collections.abc import Callable
from typing import Any


def profile_callable(
    operation: Callable[..., Any],
    *args: Any,
    top_functions: int = 20,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute one operation and return its result with profiling measurements.

    The operation is run exactly once. Profiling is process-local and
    software-only; this helper does not infer RF or device performance.
    """
    if not callable(operation):
        raise TypeError("operation must be callable")
    if type(top_functions) is not int or top_functions < 1:
        raise ValueError("top_functions must be a positive integer")
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc is already active; refusing to disturb it")

    profiler = cProfile.Profile()
    tracemalloc.start()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    try:
        result = profiler.runcall(operation, *args, **kwargs)
        cpu_seconds = time.process_time() - cpu_start
        wall_seconds = time.perf_counter() - wall_start
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, name), (primitive_calls, total_calls, total_s, cumulative_s, _callers) in stats.stats.items():
        rows.append({
            "function": f"{filename}:{line}:{name}",
            "primitive_calls": primitive_calls,
            "total_calls": total_calls,
            "self_seconds": total_s,
            "cumulative_seconds": cumulative_s,
        })
    rows.sort(key=lambda row: (-row["cumulative_seconds"], row["function"]))
    return {
        "wall_time_seconds": wall_seconds,
        "process_cpu_seconds": cpu_seconds,
        "cpu_to_wall_ratio": cpu_seconds / wall_seconds if wall_seconds else 0.0,
        "tracemalloc_current_bytes": current_bytes,
        "tracemalloc_peak_bytes": peak_bytes,
        "profiled_function_count": len(rows),
        "top_functions": rows[:top_functions],
        "result": result,
    }
