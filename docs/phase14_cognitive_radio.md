# Phase 14 — Cognitive Radio

## Scope and architecture

Phase 14 adds a software cognitive-radio control layer above the existing
SDR PHY and radio-session interfaces. The intended processing chain is:

1. Acquire bounded IQ observation windows from configured receive channels.
2. Estimate or load a calibrated idle-noise reference for each channel.
3. Perform energy detection and record channel occupancy.
4. Detect broadband energy rises and narrowband spectral peaks.
5. Identify available candidates from supplied frequency lists and sensing
   evidence.
6. Apply spectrum-allocation and adaptive-parameter policies subject to
   explicit operating limits.
7. Check primary-user protection constraints before authorizing a change.
8. Publish sensing and decision state to the monitoring dashboard.
9. Apply approved radio settings through a bounded hardware adapter.

Sensing, decision policy, radio actuation, and dashboard presentation remain
separate components. Software tests use deterministic IQ arrays and do not
claim that a live RF environment has been sensed.

## Milestones

| # | Milestone | Status |
| --- | --- | --- |
| 14.1 | Cognitive radio architecture | Architecture defined |
| 14.2 | Spectrum sensing implementation | Initial IQ energy-sensing primitive implemented |
| 14.3 | Energy detection | Noise-reference energy detector implemented |
| 14.4 | Spectrum occupancy monitoring | Per-channel occupancy classification implemented; continuous monitoring pending |
| 14.5 | Interference detection | Broadband energy-rise and narrowband spectral-peak indicators implemented |
| 14.6 | Available-channel identification | Candidate filtering and deterministic ranking implemented |
| 14.7 | Dynamic frequency selection | Pending |
| 14.8 | Spectrum allocation | Pending |
| 14.9 | Adaptive transmission parameters | Pending |
| 14.10 | Primary-user protection mechanisms | Pending |
| 14.11 | Cognitive radio decision engine | Pending |
| 14.12 | Real-time spectrum monitoring dashboard | Pending |
| 14.13 | Cognitive radio hardware validation | Pending — requires RF testing |

## Software implementation

- `src/adaptive_sdr/spectrum/sensing.py` provides mean-IQ-energy detection
  and channel-major per-channel occupancy classification.
- `src/adaptive_sdr/spectrum/interference.py` provides broadband power-rise
  and narrowband spectral-peak indicators from IQ observation windows.
- `src/adaptive_sdr/spectrum/available.py` filters caller-supplied candidate
  frequencies using occupancy and interference results. Remaining candidates
  are ranked by measured power, estimated SNR, and frequency.
- The available-channel function does not scan RF, establish regulatory
  permissions, identify signal ownership, or retune radio hardware.
- Noise-reference calibration, continuous monitoring, false-alarm and
  missed-detection characterization, and RF validation remain pending.

## Validation

Run the focused software tests from the repository root:

    python -m pytest -q tests/test_spectrum_sensing.py tests/test_spectrum_interference.py tests/test_spectrum_available.py

Do not report tests as passed until they have been run in the project
environment. Deterministic IQ tests are not a substitute for primary-user
protection assessment or over-the-air validation.
