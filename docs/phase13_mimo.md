# Phase 13 — 2x2 MIMO Implementation

## Scope and hardware boundary

Phase 13 targets a 2-transmit by 2-receive (2x2) MIMO baseband design. The intended hardware mapping is two RF channels on the transmitting USRP B210 and two RF channels on the receiving USRP B210. Software development and deterministic tests do not require connected radios. Hardware claims remain pending until the two-device RF experiment is performed.

Each B210 exposes two RF channels that are addressed as channel indices 0 and 1 through the existing UHD backend. The new MIMO radio-PHY bridge uses the existing channel-major RadioSession interface with exactly two channels per TX and RX session. It does not change the single-channel HigherOrderRadioPHY or claim end-to-end multimedia/MAC integration.

## Software implementation

- `src/adaptive_sdr/phy/mimo.py`: 2x2 least-squares flat-fading channel-matrix estimation from two independent pilot streams; spatial multiplexing; ZF and linear-MMSE detection; Alamouti 2-TX space-time coding and 2-RX combining; integer-sample alignment; reference-based complex gain/phase correction; throughput, BER and PER calculations.
- `src/adaptive_sdr/hardware/mimo_phy_session.py`: bridges two-channel TX and RX RadioSession objects to bounded channel-major IQ blocks. It handles partial TX writes and RX reads, bounded no-progress detection, spatial-stream transmission/capture, detector selection, and diversity encode/decode.
- `tests/test_mimo.py`: deterministic algorithm tests and invalid-input checks.
- `tests/test_mimo_radio_phy.py`: two-channel session bridge tests, partial I/O, spatial recovery, Alamouti recovery, configuration checks and bounded no-progress behavior.

## Assumptions and limitations

Channel estimation is flat-fading over the pilot block. The current Alamouti decoder assumes the channel remains constant across each two-slot code block. Integer sample alignment uses measured offsets; it does not estimate fractional timing, sample-clock offset or carrier-frequency offset. Reference-based correction is a software operation, not RF-chain calibration. The current bridge operates on baseband IQ blocks; it does not yet wrap the existing OFDM frame/MAC multimedia path into a complete MIMO modem.

Independent B210 devices do not become phase/time coherent merely by selecting channels 0 and 1. Shared reference-clock/PPS wiring, cross-device timing acquisition, RF-chain calibration, channel tracking, frequency-selective OFDM estimation/equalization and over-the-air verification remain hardware/integration work. No RF measurement or hardware result is claimed.

## Milestones

| # | Milestone | Software status |
| --- | --- | --- |
| 13.1 | MIMO system architecture | Implemented (2x2 channel-major design) |
| 13.2 | Multi-antenna transmitter implementation | Two-channel RadioSession TX bridge implemented; RF test pending |
| 13.3 | Multi-antenna receiver implementation | Two-channel RadioSession RX bridge implemented; RF test pending |
| 13.4 | Multi-channel synchronization | Integer sample-offset alignment implemented; clock/timing acquisition pending |
| 13.5 | Channel estimation for MIMO | Flat-fading LS pilot estimator implemented; frequency-selective estimation pending |
| 13.6 | MIMO channel matrix processing | Implemented |
| 13.7 | Spatial multiplexing implementation | Baseband and session bridge implemented |
| 13.8 | Diversity transmission implementation | Alamouti encoder, session bridge and decoder implemented |
| 13.9 | MIMO equalization | ZF and linear-MMSE baseband detectors implemented |
| 13.10 | Multi-channel calibration | Reference-based software complex correction implemented; RF calibration pending |
| 13.11 | MIMO throughput measurement | Throughput calculation implemented; measured link benchmark pending |
| 13.12 | MIMO BER and packet-loss measurement | BER/PER calculation implemented; measured link results pending |
| 13.13 | USRP hardware MIMO validation | Pending — requires two B210 devices and RF test setup |

## Validation

Run the focused software tests from the repository root:

    python -m pytest -q tests/test_mimo.py tests/test_mimo_radio_phy.py

These tests have been added but must not be reported as passed until executed in the project environment. No USRP hardware test, RF calibration, over-the-air throughput, BER or packet-loss result is claimed.
