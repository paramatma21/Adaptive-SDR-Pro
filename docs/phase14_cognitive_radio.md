# Phase 14 — Cognitive Radio

## Scope and architecture

Phase 14 provides a conservative cognitive-radio software control layer
above the SDR PHY and radio-session interfaces. The processing chain is:

1. Acquire bounded IQ observation windows from configured receive channels.
2. Use a calibrated idle-noise reference for each channel.
3. Perform energy detection and track channel occupancy.
4. Detect broadband energy rises and narrowband spectral peaks.
5. Identify and rank candidate channels from caller-supplied frequencies.
6. Select channels dynamically and allocate distinct channels to requests.
7. Adapt modulation, data-rate and transmit-power recommendations within
   explicit configured bounds.
8. Apply primary-user protection checks; missing, stale or low-confidence
   observations fail closed and block a candidate.
9. Combine sensing and policy results in a cognitive-radio decision engine.
10. Publish timestamped channel telemetry as immutable dashboard snapshots.
11. Display live IQ spectrum and occupancy/interference telemetry through the
    desktop monitor, using samples acquired from a configured UHD receiver.
12. Apply approved radio settings only through a separately validated
    hardware adapter.

Sensing, policy, radio actuation and dashboard presentation are separate. The GUI accepts a comma-separated frequency allow-list, sequentially tunes and captures each channel, displays a bounded waterfall history, and reports an advisory selected channel. The unified desktop monitoring page can invoke an injected cognitive-radio service that performs a complete scan, requires fresh spectrum observations and timestamped receiver feedback, and requests a retune only for a policy-approved frequency in the allow-list. The acquisition and retune callbacks must be bound to the active radio session by the application owner. This is not regulatory-grade primary-user detection.

## Milestones

| # | Milestone | Status |
| --- | --- | --- |
| 14.1 | Cognitive radio architecture | Implemented — software architecture defined |
| 14.2 | Spectrum sensing implementation | Implemented — IQ energy-sensing primitive |
| 14.3 | Energy detection | Implemented — noise-reference energy detector |
| 14.4 | Spectrum occupancy monitoring | Implemented — per-channel occupancy classification |
| 14.5 | Interference detection | Implemented — broadband and narrowband indicators |
| 14.6 | Available-channel identification | Implemented — candidate filtering and ranking |
| 14.7 | Dynamic frequency selection | Implemented — deterministic policy selection from supplied candidates |
| 14.8 | Spectrum allocation | Implemented — distinct channel assignment by request priority |
| 14.9 | Adaptive transmission parameters | Implemented — bounded advisory power, modulation and rate recommendations |
| 14.10 | Primary-user protection mechanisms | Implemented — protected ranges and fail-closed freshness/confidence checks |
| 14.11 | Cognitive radio decision engine | Software integration implemented — combines complete scan observations, fresh timestamped receiver feedback, primary-user observations, protection, allocation and adaptation; runtime providers must be bound to the active MAC/radio session |
| 14.12 | Real-time spectrum monitoring dashboard | Implemented — multi-frequency scan allow-list, sequential frequency switching, bounded waterfall visualization, advisory channel selection and unified-GUI scan/switch action; RF validation pending |
| 14.13 | Cognitive radio hardware validation | Pending — requires two-USRP RF testing |

## Software implementation

- `sensing.py`: mean-IQ-energy detection and per-channel occupancy.
- `interference.py`: broadband power-rise and narrowband spectral-peak
  indicators from IQ observation windows.
- `available.py`: candidate filtering and deterministic ranking.
- `policy.py`: dynamic candidate selection, priority-based allocation,
  bounded advisory transmission adaptation, primary-user protection and
  the combined cognitive-radio decision engine.
- `dashboard.py`: thread-safe channel telemetry ingestion and immutable
  dashboard snapshots.
- `scanning.py`: validated multi-frequency scan allow-list, complete-sweep tracking, per-frequency FFT rows and bounded waterfall history.
- `decision_service.py`: fresh scan gating, timestamped `LiveReceiverFeedback`, and a `MacReceiverFeedbackProvider` that consumes a session-bound MAC quality report plus measured peer ACK/NACK packet-error rate (PER).
- `desktop/services/cognitive_radio.py`: scan/decision/retune orchestration that fails closed when feedback is missing or stale and constrains retuning to the configured allow-list.
- `gui/spectrum_monitor.py`: live UHD RX acquisition, sequential multi-frequency tuning, IQ spectrum analysis and Tkinter waterfall presentation.
- `desktop/application.py`: unified GUI action to scan, select and switch when a live cognitive-radio service is injected.
- `apps/spectrum_monitor.py`: desktop application entry point.
- Primary-user protection requires an observation for each candidate.
  Missing, stale, uncertain or detected primary-user state blocks that
  candidate. Protected frequency ranges are always blocked.
- Transmission recommendations are advisory only. They do not change radio
  settings and must be checked against the actual regional allocation,
  license, device and operating constraints before actuation.
- Spectrum availability results depend on calibrated receiver measurements.
  The software does not establish legal permission to transmit.

## Launch

From the repository root, using the Python 3.12 SDR environment with UHD
installed:

    python apps/spectrum_monitor.py

Select the B210 serial and enter center frequency, sample rate, RX gain, and
the calibrated idle-noise power reference. The monitor displays spectrum and occupancy/interference measurements for each configured scan frequency. Enter multiple center frequencies as comma-separated MHz values to scan sequentially. The automatic selection is advisory; the unified GUI retune callback must be bound to the active session and must obey the configured allow-list.

## Validation

Run focused Phase 14 tests from the repository root:

    python -m pytest -q tests/test_spectrum_sensing.py tests/test_spectrum_interference.py tests/test_spectrum_available.py tests/test_spectrum_policy.py tests/test_spectrum_dashboard.py tests/test_spectrum_gui.py

Run the full software suite with:

    python -m pytest -q -ra -W error

The expanded Phase 14 focused test set, including the GUI tests, passed
**38 tests** on 2026-12-31. The complete repository software suite later
passed **2,369 tests, 197 subtests, with 43 skipped** in the latest run.
Deterministic IQ tests are not a substitute for two-device RF validation.

## Hardware validation checklist (14.13)

Hardware validation remains pending until performed with the two USRP B210s.
The validation record must include device serials, antenna/cable setup,
regionally permitted test frequencies, sample rate, gains, calibrated noise
reference, observation duration, occupancy/interference logs, selected
channel, primary-user protection behavior, measured packet error rate,
and evidence that no prohibited or protected frequency was used. Test only
within applicable spectrum authorization and power limits. Confirm that
stale or missing primary-user observations prevent a channel change.
