# Phase 17.3 — Packet-loss reduction

## Implementation

Extended the deterministic shared-clock OFDM/TDD simulation with configurable
consecutive erasures of the first reliable DATA packet from a selected sender.
The simulator tracks retransmission attempts for that exact packet identity,
rather than erasing unrelated later DATA packets. The default remains one
initial erasure, preserving the existing Phase 9 simulation workload.

The new stress test erases the same reliable DATA packet on its first three
transmission attempts. It then verifies robust retransmission, exact delivery
of all 14 application messages, positive reliable acknowledgement, and zero
pending or failed reliable messages. The simulation still uses the existing
selective-repeat ARQ, adaptive timeout, bitmap ACK, and robust retry path; no
wire format or runtime retry policy is changed.

## Validation

**Validation PASS:** the developer ran the focused stress test and existing integrated
simulation regression on Laptop 1:

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_phase17_packet_loss.py tests/test_mac_integrated_simulation.py
```

The combined command completed with **6 passed**. This is software-only loss-injection evidence. It does not measure packet loss
over the air or establish RF performance. A test PASS will show that the
existing reliable transport recovers from the tested deterministic burst-loss
scenario; it must not be presented as a measured percentage reduction in
wireless packet loss.
