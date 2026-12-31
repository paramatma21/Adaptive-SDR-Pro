# Project Roadmap

## Current roadmap: 18 phases (Phase 0–17)

Software development is completed phase-by-phase first. Two-USRP B210 hardware and over-the-air validation will be performed after the software work across the roadmap is complete.

| Phase | Description | Software status |
| --- | --- | --- |
| 0–8 | Software foundation, SDR, PHY, OFDM and AI | ✅ Completed |
| 9 | Bidirectional MAC and communication protocols | ✅ Completed |
| 10 | Live video communication | ✅ Completed |
| 11 | Advanced AI controller | ✅ Software completed — controller/MAC/TDD/media integration; 82 tests and 5 subtests passed; 16,000-decision benchmark passed |
| 12 | Higher-order modulation implementation and RF validation | ✅ Software integration validated — 13 focused tests passed; cumulative suite 2,088 passed, 237 subtests passed, 0 skipped; real B210 RF validation pending |
| 13 | MIMO implementation | 🟡 2x2 baseband algorithms and two-channel RadioSession bridge implemented; included in the passing cumulative software suite; B210 RF validation pending |
| 14 | Cognitive radio | 🟡 Software sensing/policy and live UHD spectrum monitor GUI implemented; 38 focused Phase 14 tests reported passing on 2026-12-31; two-B210 RF validation pending |
| 15 | Security and networking | 🟡 Security and multi-node networking software implemented; focused tests added but not yet executed; two-device/B210 integration validation pending |
| 16 | Unified desktop application | Pending |
| 17 | Performance optimization, hardware and research validation | Software work pending; hardware validation deferred |

## Latest cumulative software validation

The developer reported the following complete test-suite result on 2026-12-31, using Windows, Python 3.12, and the `asdr-ai` environment after installing the optional native multimedia dependencies:

- **2,088 passed**
- **237 subtests passed**
- **0 skipped**
- **0 failed**
- **0 warnings**
- Command: `python -m pytest -q -ra -W error`

This confirms the software tests passed in that environment. It does not establish RF, two-device, or over-the-air hardware qualification. The Phase 14 tests added after that run have not yet been executed.

## Phase 9 — software completion evidence

Phase 9 software implementation and its cumulative software validation are complete. The repository includes the bidirectional MAC, reliability and retransmission mechanisms, sequencing, feedback, flow control, QoS, integrated link simulation, and the Phase 9.20 cumulative validation audit.

See [Phase 9 final validation](docs/phase9_final_validation.md). The final audit is software evidence; it does not certify independent hardware clocks, RF performance, or over-the-air operation.

## Phase 10 — software completion evidence

The approved Phase 10 software roadmap (10.1–10.20) is complete, including multimedia architecture, audio/video processing, adaptation, prioritization, bidirectional simulation, benchmarking, and cumulative software validation.

The multimedia simulation and native codec benchmarks are software tests. They do not prove live multimedia transmission between the two USRP B210 devices.

## Phase 11 — Advanced AI Controller (software completed)

The Phase 11 software controller, MAC/TDD DATA-profile runtime, and
Phase 10 adaptive multimedia-runtime adapter are committed. The developer
ran the Phase 11 compile and integration validation successfully:
**82 passed, 5 subtests passed** in 51.91 seconds. The reproducible software
benchmark completed **16,000 fresh-feedback decisions**, with median latency
0.023399945 ms, p95 latency 0.049300027 ms, and 35,024.91 decisions/second.

All 14 Phase 11 software milestones are implemented and the integrated
software validation is PASS. Transmit-power recommendations remain advisory;
the BER predictor has not been calibrated against RF measurements. No USRP
or over-the-air hardware validation was performed; that remains deferred
until the software roadmap is complete. See
[Phase 11 validation](docs/phase11_advanced_ai_controller.md).

## Phase 14 — Cognitive Radio

The Phase 14 software architecture and milestones 14.1–14.12 are implemented:
energy sensing and occupancy, broadband/narrowband interference indicators,
candidate-channel identification, dynamic selection, priority-based spectrum
allocation, bounded advisory transmission adaptation, fail-closed primary-user
protection, combined decision engine, and thread-safe dashboard telemetry.
A Tkinter desktop monitor now acquires live IQ samples through the UHD receive
backend and displays the sampled spectrum plus occupancy/interference
indicators for one configured center frequency. It does not perform a
multi-frequency sweep or transmit.

The 33 core Phase 14 tests passed on 2026-12-31 before the GUI integration.
A new GUI analysis test module has been added and must be executed before the
expanded Phase 14 test set is reported as PASS. Milestone 14.13, two-B210 RF
hardware validation, remains pending.

## Remaining software work

- Phase 12: higher-order modulation software implementation and software validation are complete; real B210 RF qualification remains pending.
- Phase 13: 2x2 MIMO baseband primitives and a two-channel RadioSession PHY bridge are implemented and included in the passing cumulative software suite. Cross-device synchronization, RF calibration, complete OFDM/MAC multimedia integration, and B210 over-the-air validation remain pending.
- Phase 14: software milestones 14.1–14.12 implemented, including the live UHD spectrum monitor GUI; 33 core tests passed before GUI addition; new GUI test execution and B210 RF validation pending.
- Phase 15: security and networking software.
- Phase 16: unified desktop application.
- Phase 17: software performance optimization and research validation.

## Hardware validation boundary

Do not mark RF or hardware-dependent requirements complete based only on software simulation. After the software phases are complete, validate the relevant functions with the two USRP B210 devices, including live bidirectional communication, higher-order modulation RF performance, MIMO, cognitive-radio operation where applicable, and full-system performance.

## Development workflow

Development and repository updates are performed on the primary laptop. The second laptop is used when two-device over-the-air hardware testing is required.

Experimental extensions, including semantic communication, JSCC, digital twins, ISAC and FPGA acceleration, remain research options and are not counted as completed roadmap phases.
