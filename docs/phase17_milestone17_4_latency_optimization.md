# Phase 17.4 — Latency optimization

## Implementation

The shared-clock software OFDM/TDD simulation now supports a configurable
symmetric TDD slot duration. The simulation default is reduced from 10 ms to
5 ms per direction, retaining the existing 1 ms guard intervals. This creates
more frequent transmit opportunities and targets the wait before a queued
voice/video/control packet can obtain its direction's slot.

The change is confined to the simulation configuration and its TDD plan. The
standalone TDD scheduler defaults, MAC wire format, modulation, coding, ARQ
policy and physical-radio settings are unchanged. The regression compares
the optimized 5 ms schedule with the prior 10 ms schedule, requiring exact
delivery of all 14 messages and no worse p95 application delivery latency.

A shorter slot increases guard-interval overhead, so throughput and total
runtime must also be checked. The change is not considered validated until
the focused tests pass and latency/throughput results are reviewed.

## Validation

Pending developer run on Laptop 1:

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_phase17_latency.py tests/test_mac_integrated_simulation.py tests/test_phase17_packet_loss.py
```

This is software-only simulated TDD latency evidence. It does not measure
independent-clock scheduling or latency over the two USRP B210 radios.
