# Project Roadmap

## Current roadmap: 18 phases (Phase 0–17)

Software development is completed phase-by-phase first. Two-USRP B210 hardware and over-the-air validation will be performed after the software work across the roadmap is complete.

| Phase | Description | Software status |
| --- | --- | --- |
| 0–8 | Software foundation, SDR, PHY, OFDM and AI | ✅ Completed |
| 9 | Bidirectional MAC and communication protocols | ✅ Completed |
| 10 | Live video communication | ✅ Completed |
| 11 | Advanced AI controller | In progress — controller, MAC/TDD DATA-profile integration and adaptive multimedia-runtime adapter committed; measured benchmark and cumulative validation pending |
| 12 | Higher-order modulation implementation and RF validation | Software pending; RF validation deferred |
| 13 | MIMO implementation | Pending |
| 14 | Cognitive radio | Pending |
| 15 | Security and networking | Pending |
| 16 | Unified desktop application | Pending |
| 17 | Performance optimization, hardware and research validation | Software work pending; hardware validation deferred |

## Phase 9 — software completion evidence

Phase 9 software implementation and its cumulative software validation are complete. The repository includes the bidirectional MAC, reliability and retransmission mechanisms, sequencing, feedback, flow control, QoS, integrated link simulation, and the Phase 9.20 cumulative validation audit.

See [Phase 9 final validation](docs/phase9_final_validation.md). The final audit is software evidence; it does not certify independent hardware clocks, RF performance, or over-the-air operation.

## Phase 10 — software completion evidence

The approved Phase 10 software roadmap (10.1–10.20) is complete, including multimedia architecture, audio/video processing, adaptation, prioritization, bidirectional simulation, benchmarking, and cumulative software validation.

The multimedia simulation and native codec benchmarks are software tests. They do not prove live multimedia transmission between the two USRP B210 devices.

## Phase 11 — Advanced AI Controller (in progress)

The initial software controller is committed in
`src/adaptive_sdr/intelligence/advanced_controller.py`, with focused tests in
`tests/test_advanced_controller.py` and milestone documentation in
`docs/phase11_advanced_ai_controller.md`. It accepts sequenced receiver
measurements, rejects stale/replayed feedback, predicts channel trends, and
produces conservative modulation/coding/rate, bounded transmit-power
recommendations, multimedia budgets and confidence diagnostics. Online
statistics consume explicit delivery outcomes only.

The focused initial Phase 11 controller test suite was run by the developer
and reported PASS. The Phase 9 MAC quality-report adapter, MAC/TDD DATA
profile runtime, and adapter to the Phase 10 adaptive multimedia transmit
runtime are now committed. New runtime integration tests and the reproducible
controller benchmark are committed but still require execution in the
developer's project environment. Complete cumulative Phase 11 validation
remains outstanding. No USRP or RF hardware was used.

## Remaining software work

- Phase 11: advanced AI controller.
- Phase 12: higher-order modulation software implementation and preparation for later RF qualification.
- Phase 13: MIMO software implementation.
- Phase 14: cognitive-radio software.
- Phase 15: security and networking software.
- Phase 16: unified desktop application.
- Phase 17: software performance optimization and research validation.

## Hardware validation boundary

Do not mark RF or hardware-dependent requirements complete based only on software simulation. After the software phases are complete, validate the relevant functions with the two USRP B210 devices, including live bidirectional communication, higher-order modulation RF performance, MIMO, cognitive-radio operation where applicable, and full-system performance.

## Development workflow

Development and repository updates are performed on the primary laptop. The second laptop is used when two-device over-the-air hardware testing is required.

Experimental extensions, including semantic communication, JSCC, digital twins, ISAC and FPGA acceleration, remain research options and are not counted as completed roadmap phases.
