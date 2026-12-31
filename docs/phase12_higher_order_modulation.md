# Phase 12 — Higher-Order Modulation RF Validation

## Approved milestones

1. Higher-order modulation transmitter integration.
2. Higher-order modulation receiver integration.
3. Constellation mapping and demapping validation.
4. Synchronization and carrier recovery.
5. Channel estimation and equalization.
6. EVM measurement.
7. BER and packet-error-rate measurement.
8. RF gain and signal-level optimization.
9. Frequency-offset compensation.
10. Modulation performance under different SNR conditions.
11. Real USRP B210 RF transmission testing.
12. AI-assisted modulation selection validation.
13. Final RF modulation performance report.

## Software-first boundary

The software implementation and software validation are developed first. Actual two-USRP B210 transmission, RF gain tuning, and over-the-air measurements remain deferred until the software roadmap is complete. No software test is evidence of RF qualification.

## Existing PHY components reviewed

The current repository already provides:
- Gray-labelled PSK/QAM constellation mapping and hard/soft demapping.
- Framed OFDM transmission with a robust BPSK bootstrap header and selectable payload modulation/coding.
- Buffered OFDM reception, frame detection, carrier-frequency-offset correction, channel tracking, pilot-based equalization, and CRC-protected frame decoding.
- Reference EVM, BER, channel, and synchronization measurement components.
- Persistent RadioSession and UHD streaming abstractions with explicit TX opt-in.

These existing modules are reused rather than replaced.

## Phase 12.1–12.2 implementation started

Added adaptive_sdr.hardware.HigherOrderRadioPHY in
src/adaptive_sdr/hardware/phy_session.py.

The adapter:
- Connects the existing framed OFDM transmitter and receiver to bounded radio sessions.
- Supports one shared half-duplex session or separate TX and RX sessions for a two-radio link.
- Splits TX IQ into bounded blocks and retries partial writes without skipping samples.
- Zero-pads only the final transport block and reports both actual and padded sample counts.
- Captures a caller-specified frame window using bounded RX blocks and handles partial reads.
- Applies a configurable digital peak ceiling before handing samples to UHD.
- Verifies single-channel operation and matching TX/RX sample rates and OFDM parameters.
- Does not open a radio or transmit during import or construction; RF activity requires an explicit transmit() call.

Added tests/test_higher_order_radio_phy.py for simulated framed round trips, supported higher-order profiles, separate-session construction, and invalid configurations.

## Verification status

Recorded software validation on the `develop` branch:

- Python compile check: PASS.
- Focused higher-order radio PHY tests: **13 passed**.
- Full software test suite: **2,033 passed, 30 skipped**, with 2 warnings.

These results validate the software/simulated-radio path only. No B210 was opened and no over-the-air RF transmission was performed. Hardware milestones 8 and 11, plus the RF-dependent portions of milestones 12–13, remain unverified and deferred.

## Known integration contract

The receiver capture call currently requires the caller to supply the expected IQ sample count and a positive post-equalization noise-variance estimate. This is explicit rather than guessing frame boundaries or demapper confidence. Later Phase 12 work must validate and improve measurement/calibration using deterministic impairment tests before any hardware qualification.