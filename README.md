# Adaptive-SDR-Pro

AI-driven high-speed bidirectional real-time wireless communication research platform.

## Project status

<em>Phases 0–10: software implementation and cumulative validation complete.</em>

The project has completed the repository and development foundation, SDR/DSP and bidirectional MAC foundations, adaptive AI/modulation work, and the approved real-time multimedia software roadmap. The complete cumulative software test suite was run in both supported Conda environments (`asdr-sdr` and `asdr-ai`), and the native Opus/H.264 multimedia benchmark passed.

**Hardware qualification is separate and is not claimed by the software PASS.** The final Phase 0–10 validation did not open either USRP B210 or perform an over-the-air test. The Phase 10.18 bidirectional media transport result is a deterministic software simulation; its native Opus and H.264 codec round trips are benchmarked separately in memory, not transmitted through the simulated PHY or RF link.

## Completed phases

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Repository backup and cleanup | Complete |
| 1 | Software setup and local functional verification | Complete |
| 2 | Architecture, package structure, interfaces, environment records and smoke tests | Complete |
| 3 | Persistent SDR engine | Complete |
| 4 | Analog and digital modulation | Complete |
| 5 | Synchronization, equalization and forward error correction | Complete |
| 6 | OFDM and bidirectional medium-access control | Complete |
| 7 | High-speed multimedia transport and resumable files | Complete |
| 8 | AI channel analysis, modulation recognition and adaptive modulation/rate control | Complete |
| 9 | Bidirectional MAC, reliability, feedback, flow control and integrated link simulation | Complete |
| 10 | Real-time multimedia architecture, audio/video pipeline, adaptation, prioritization, simulation and benchmarking (20 milestones) | Complete |

See [ROADMAP.md](ROADMAP.md) for the phase summary and all 20 Phase 10 milestones. Implementation notes and validation scope are in the [docs](docs/) directory, including the [Phase 8 final validation](docs/phase8_final_validation.md), [Phase 9 final validation](docs/phase9_final_validation.md), and [Phase 10 remaining implementation and final validation notes](docs/phase10_remaining_15_20.md).

## Development environment

- Windows 11
- Python 3.12
- GNU Radio 3.10.12
- UHD 4.8
- C++20
- Separate Conda environments: `asdr-sdr` and `asdr-ai`
- Two USRP B210 devices reserved for subsequent hardware validation
- Development is performed on the primary laptop; the second laptop is used for over-the-air testing.

## Software validation

From the repository root, with the project source on `PYTHONPATH`, run the test suite in each supported environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest -q -rs
```

The final cumulative PASS was confirmed after running the complete suite in both `asdr-sdr` and `asdr-ai`, followed by the native multimedia benchmark. See [Phase 10 validation instructions](docs/phase10_remaining_15_20.md) for the complete command.

## Remaining work

Phases 11–13 remain planned: cognitive radio and networking, security and unified desktop application, and real USRP hardware validation and optimization. These are not included in the Phase 0–10 completion claim.
