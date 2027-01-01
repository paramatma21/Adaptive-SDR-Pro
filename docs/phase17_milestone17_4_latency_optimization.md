# Phase 17.4 — Latency optimization

## Implementation

The first experiment reduced the symmetric TDD slots from 10 ms to 5 ms.
Validation showed that 5 ms slots were too short for some existing OFDM
bursts: the integrated simulation failed delivery, adaptation and retransmission
checks. That experiment was rejected and the 10 ms slot duration is retained.

The corrected experiment keeps each TX slot at 10 ms and reduces the
inter-direction guard interval from 1 ms to 0.5 ms. This reduces schedule
turnaround overhead without reducing the time available for an OFDM burst.
The guard is configurable through `SimulationConfig.tdd_guard_ns`; the
standalone TDD scheduler defaults and radio settings are unchanged.

Regression tests compare p95 application delivery latency at 0.5 ms and
1 ms guards, require exact delivery of all 14 messages, and validate the
guard-duration bounds. Throughput and the existing packet-loss tests must
also pass before this milestone can be marked PASS.

## Validation

**PASS — Laptop 1 software validation:** 12 tests passed in 13.76 seconds across latency, integrated MAC simulation, and packet-loss regression tests. The optimized 0.5 ms guard retained exact delivery and met the p95 latency comparison. The integrated TDD timing assertion uses the same 10 ms/10 ms/0.5 ms schedule as the simulation.

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_phase17_latency.py tests/test_mac_integrated_simulation.py tests/test_phase17_packet_loss.py
```

This is software-only simulated TDD latency evidence. It does not measure
independent-clock scheduling or latency over the two USRP B210 radios.
