# Phase 14 — Cognitive Radio

## Scope and architecture

Phase 14 adds a software cognitive-radio control layer above the existing
SDR PHY and radio-session interfaces. The intended processing chain is:

1. Acquire bounded IQ observation windows from configured receive channels.
2. Estimate or load a calibrated idle-noise reference for each channel.
3. Perform energy detection and record channel occupancy with timestamps.
4. Identify interference and rank candidate channels using measured evidence.
5. Apply spectrum-allocation and adaptive-parameter policies subject to
   explicit operating limits.
6. Check primary-user protection constraints before authorizing a change.
7. Publish sensing and decision state to the monitoring dashboard.
8. Apply approved radio settings through a bounded hardware adapter.

Sensing, decision policy, radio actuation, and dashboard presentation remain
separate components. Software tests use deterministic IQ arrays and do not
claim that a live RF environment has been sensed.

## Milestones

| # | Milestone | Status |
| --- | --- | --- |
| 14.1 | Cognitive radio architecture | In progress — architecture defined |
| 14.2 | Spectrum sensing implementation | Initial IQ energy-sensing primitive implemented |
| 14.3 | Energy detection | Initial noise-reference energy detector implemented |
| 14.4 | Spectrum occupancy monitoring | Per-channel occupancy result implemented; continuous monitoring pending |
| 14.5 | Interference detection | Implemented — broadband energy-rise and narrowband spectral-peak indicators; RF validation pending |
| 14.6 | Available-channel identification | Pending |
| 14.7 | Dynamic frequency selection | Pending |
| 14.8 | Spectrum allocation | Pending |
| 14.9 | Adaptive transmission parameters | Pending |
| 14.10 | Primary-user protection mechanisms | Pending |
| 14.11 | Cognitive radio decision engine | Pending |
| 14.12 | Real-time spectrum monitoring dashboard | Pending |
| 14.13 | Cognitive radio hardware validation | Pending — requires RF testing |

## Initial software implementation

- src/adaptive_sdr/spectrum/sensing.py provides a mean-IQ-energy detector
  and channel-major per-channel occupancy classification.
- The detector compares measured mean complex-sample power against a
  configurable margin above a caller-supplied idle-noise power reference.
- The noise reference must use the same sample-power units as the IQ input.
  Calibration, noise-floor tracking, false-alarm/missed-detection
  characterization, continuous scanning, and RF validation are not yet
  implemented.

## Milestone 14.5 — interference detection\n\n- `src/adaptive_sdr/spectrum/interference.py` implements a Hann-windowed spectral-peak detector and a broadband power-rise detector.\n- Results include detection type, measured power, broadband threshold, peak FFT bin, peak-to-median PSD ratio, and spectral flatness.\n- The detector does not identify signal ownership or distinguish a licensed primary user from other emitters. Noise-reference calibration, sample-rate-aware frequency reporting, continuous monitoring, and RF characterization remain future work.\n\n## Validation

Run the focused software tests from the repository root:

    python -m pytest -q tests/test_spectrum_sensing.py tests/test_spectrum_interference.py

Do not report the tests as passed until they have been run in the project
environment. Deterministic IQ tests are not a substitute for primary-user
protection assessment or over-the-air validation.
