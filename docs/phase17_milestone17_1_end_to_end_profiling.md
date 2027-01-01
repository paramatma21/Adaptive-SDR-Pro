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

## Validation results

- Focused profiler tests: **8 passed in 0.78s**.
- End-to-end benchmark: **PASS** using the Conda environment launcher.
- Profiled wall time: **49.261 s**; process CPU time: **49.375 s**; CPU/wall ratio: **1.0023**.
- Python-traced peak memory: **13,021,462 bytes** (about 13.02 MB).
- Aggregate simulated transport goodput: **255,877 bps**; all application payloads were exact.
- Audio and video simulated transport each delivered **8/8 units**.
- H.264 codec round-trip: **249.79 fps**, PSNR **32.87 dB**; 60/60 decoded frames exact.
- Opus and H.264 native codec checks both passed.

The direct interpreter invocation failed to initialize PyAV's native DLLs in
this Windows session. Running through `conda run -n asdr-sdr` correctly
activated the environment and resolved the DLL-loading issue without package
reinstallation. Use the environment launcher for this benchmark:

```powershell
& "$env:USERPROFILE\\radioconda\\Scripts\\conda.exe" run -n asdr-sdr python scripts/profile_end_to_end.py
```

Focused tests can still be run with the environment's Python executable:

```powershell
& "$env:USERPROFILE\\radioconda\\envs\\asdr-sdr\\python.exe" -m pytest -v tests/test_end_to_end_profiling.py
```

