# Phase 9.18 — High-speed MAC packet processing

Optimize existing CPU hot paths, rather than replace the PHY, add another
protocol, remove error checks, or send more traffic. The MAC v1, fragment
v1 and sequenced fragment v1 wire formats, content-derived packet IDs, CRCs,
message IDs, sequence numbers, ARQ ownership, QoS policy and flow-control
rules are unchanged. No new dependencies, threads, radio settings or GPU
requirement.

## Optimized paths

1. **Sequenced transmit:** share validated SDU splitting and one SDU
   checksum between standalone and sequenced fragmentation. Stream fragment
   objects directly into the outer sequenced packet constructor instead of
   encoding a standalone inner PDU, decoding/hashing it again, and wrapping
   it. Commit message and sequence counters only after packet construction.
2. **Sequenced receive:** decode and validate the actual received sequence
   envelope and its content-derived identity. Validate peer addresses, session,
   actual complete PDU size, fragment geometry, SDU size and fragment limits.
   Only then pass the decoded fragment into the same existing bounded
   reassembly state machine. No synthetic inner packet or duplicated
   encode/hash/decode of the already validated fragment. Standalone fragment
   reception still validates its own wire identity. Reassembly CRC, duplicate,
   conflict, capacity, sequence and terminal rules remain in force.
3. **TX queue reconciliation:** fully validate every newly submitted reliable
   PDU via the canonical sequenced parser, as before. Retain the resulting
   sequence on its immutable queue record. Reconciliation, lease preparation
   and eligibility checks now reuse that sequence for a lookup in the live
   ARQ pending table (including packet equality verification). No second
   retry owner or persistent unbounded cache; the memo is freed with its
   record. ACK, cancellation and session reset still prune queued packets.
   Maintain queued bytes from the existing atomic admission totals rather
   than summing the entire queue again, excluding the active lease.

Existing APIs and serialized per-session ownership remain the same. The
private queue record memo does not participate in equality or representation.
As before, these are local integrity mechanisms, not authentication.

## Validation and profiling

The regression tests in `tests/test_mac_packet_processing.py` compare
complete encoded MAC wire bytes against the original layered TX algorithm,
verify out-of-order delivery/duplicates and single decode, reject invalid
identity/address/session/geometry/MTU, and check that queue admission still
parses new items, while later processing checks live ARQ without repeating
the parser. Existing MAC tests cover bitmap acknowledgements, retries,
QoS, flow control and actual simulated bidirectional OFDM transport.

Run this CPU-only benchmark from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run --no-capture-output -n asdr-sdr python benchmarks/phase9_packet_processing.py
```

Default workload: 300 SDUs x 16 full fragments per trial, 512-byte MAC PDU
limit, 64 reliable queued packets and 1200 queue snapshots per trial,
five timed repeats following warmup. Each trial checks exact payload delivery
and queue occupancy. The benchmark reports median generation and reassembly
packets per second, and median queue snapshots per second. Queue snapshots are
not transmitted packets. To compare with Phase 9.17, run the same benchmark
script with PYTHONPATH pointing to a separate checkout of commit
`78fe1bec9489c59626978626a23ef7967061710d`, using the same software and machine.
Keep the current branch intact; do not revert the project for benchmarking.

These rates exclude PHY modulation/demodulation, radio I/O, TDD waiting, error
recovery, RF conditions and application overhead. They are not an OTA
throughput estimate. Absolute numbers vary by platform, CPU and load.
A timing threshold is deliberately not a unit-test assertion, since
scheduler noise and CPU configuration are uncontrolled.
