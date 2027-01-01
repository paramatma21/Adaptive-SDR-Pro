# Phase 17.1 — End-to-end system performance profiling

## Implementation

Added `adaptive_sdr.multimedia.profiling.profile_callable` and the
`scripts/profile_end_to_end.py` command. The command profiles the existing
combined software benchmark, which includes bidirectional simulated
MAC/OFDM/TDD multimedia transport plus independent in-memory Opus and H.264
codec checks.

The report records:

- End-to-end wall-clock and process CPU time, plus CPU-to-wall ratio.
- Current and peak Python-traced memory allocation.
- Number of profiled functions and the highest cumulative-time functions.
- Benchmark workload sizes, Python/platform/NumPy environment, and the
  underlying benchmark report.

The profiler runs the selected operation once and does not alter its
configuration or communication algorithms. It rejects an already-active
`tracemalloc` session rather than taking ownership of another caller's
tracing state.

## Run

From the repository root in the project's Python environment:

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" scripts/profile_end_to_end.py
```

Optional workload sizing:

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" scripts/profile_end_to_end.py --audio-frames 100 --video-frames 60 --top-functions 20
```

The command prints a JSON report to stdout and does not create output files.
The frame arguments control the independent native codec checks; the
simulated transport workload remains the existing deterministic scenario.

## Validation boundary

This milestone is software profiling only. The transport leg uses simulated
MAC/OFDM/TDD and synthetic media access units; codec checks are in-memory.
No media capture devices, USRPs, or RF link are opened. Python-traced memory
does not include all native-library or GPU allocations. Results are a
reproducible software baseline, not measured RF goodput, RF packet loss,
hardware latency, or complete system resource consumption.

Focused tests:
`python -m pytest -v tests/test_end_to_end_profiling.py`
