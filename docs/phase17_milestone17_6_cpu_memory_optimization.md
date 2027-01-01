# Phase 17.6 — CPU and memory optimization

## Implementation

Reduced repeated Python work in the shared-clock MAC/OFDM simulation's
completion loop. Previously, every simulation iteration rebuilt the complete
delivery-report list, compared payloads, generated SHA-256 digests, and
allocated per-message report dictionaries even though only a boolean
completion decision was needed.

The loop now uses a direct delivery-state check against the sender's message
map and receiver's stored indication. It verifies payload bytes, stream ID,
and delivery policy without constructing report rows or computing hashes.
The full report, including expected and received SHA-256 values, is still
generated once after the simulation loop, so the external report schema and
integrity evidence remain unchanged.

## Validation

Focused tests cover exact delivery and rejection of missing or mismatched
payload, stream, and policy state. Run:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_phase17_cpu_memory.py tests/test_mac_integrated_simulation.py tests/test_phase17_packet_loss.py tests/test_phase17_latency.py
```

Then rerun the end-to-end software benchmark:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python scripts/profile_end_to_end.py
```

**Validation PASS: 18 focused tests passed in 14.32s** across the CPU/memory
regression, integrated MAC simulation, packet-loss recovery and latency suites.
The updated end-to-end benchmark also reported PASS. Compared with the previous
Phase 17.2 profile (20.53s wall, 21.03s process CPU, 13.03 MB Python-traced
peak), the new profile measured 18.93s wall, 19.45s process CPU and 13.02 MB
peak. This is approximately 7.8% lower wall time and 7.5% lower process CPU
time; peak traced memory is effectively unchanged (about 0.1% lower). The
benchmark reported 268.14 kbps simulated aggregate goodput and exact delivery
of all 8 synthetic audio and 8 synthetic video units. The software benchmark
does not use USRP hardware or physical media capture.

## Scope

This is a software simulation optimization. It does not claim measured
hardware CPU/memory savings or RF performance improvement.
