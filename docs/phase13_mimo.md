# Phase 13 — 2x2 MIMO Implementation

## Scope and hardware boundary

Phase 13 targets a 2-transmit by 2-receive (2x2) MIMO baseband design. The intended hardware mapping is two RF channels on the transmitting USRP B210 and two RF channels on the receiving USRP B210. Software development and deterministic tests do not require connected radios. Hardware claims remain pending until the two-device RF experiment is performed.

The existing hardware configuration accepts B210 channel indices 0 and 1, and the UHD adapter configures and streams the selected channels as a channel-major IQ array. This is the integration point for the MIMO PHY. A shared clock/time reference, RF-chain calibration and over-the-air synchronization still require hardware qualification.

## Software implementation

The module src/adaptive_sdr/phy/mimo.py provides:
- 2x2 least-squares flat-fading channel-matrix estimation from two independent pilot streams.
- Two-stream spatial multiplexing and zero-forcing / linear-MMSE detection.
- Alamouti 2-TX space-time block coding and 2-RX combining.
- Integer-sample alignment of two receive streams over their common interval.
- Per-receive-chain complex gain/phase correction from known references.
- Throughput, bit-error-rate (BER) and packet-error-rate (PER) calculations.

All IQ arrays use channel-major shape (2, N). Channel estimation assumes a flat channel over the pilot block. The Alamouti decoder assumes the channel remains constant across each two-slot code block. The integer alignment routine does not estimate fractional timing or carrier-frequency offset. These limitations are explicit; they are not substitutes for RF calibration, clock synchronization or channel tracking.

## Milestones

| # | Milestone | Software status |
| --- | --- | --- |
| 13.1 | MIMO system architecture | Implemented in this design |
| 13.2 | Multi-antenna transmitter interface | Existing two-channel UHD TX interface; integration tests pending |
| 13.3 | Multi-antenna receiver interface | Existing two-channel UHD RX interface; integration tests pending |
| 13.4 | Multi-channel sample alignment | Implemented (integer offsets) |
| 13.5 | 2x2 flat channel estimation | Implemented (least squares) |
| 13.6 | MIMO channel-matrix processing | Implemented |
| 13.7 | Spatial multiplexing | Implemented |
| 13.8 | Alamouti diversity transmission | Implemented |
| 13.9 | ZF and MMSE MIMO equalization | Implemented |
| 13.10 | Per-channel complex calibration | Implemented (software reference correction) |
| 13.11 | Throughput measurement | Implemented |
| 13.12 | BER and packet-loss measurement | Implemented |
| 13.13 | USRP hardware MIMO validation | Pending |

## Validation status

Deterministic tests are in tests/test_mimo.py. They cover exact channel recovery, spatial stream recovery, MMSE detection, Alamouti round-trip, integer sample alignment, complex calibration and link metrics, plus invalid-input handling. Run with:

    python -m pytest -q tests/test_mimo.py

Do not report these tests as passed until they have actually been run. No USRP hardware test, RF calibration, over-the-air throughput, BER or packet-loss result is claimed by this software implementation.
