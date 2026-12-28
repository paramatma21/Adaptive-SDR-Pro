# Project Roadmap

## Current roadmap: 18 phases (Phase 0–17)

| Phase | Description | Status |
| --- | --- | --- |
| 0–8 | Software foundation, SDR, PHY, OFDM and AI | ✅ Completed |
| 9 | Bidirectional MAC and communication protocols | 70% |
| 10 | Live video communication | Pending |
| 11 | Advanced AI controller | Pending |
| 12 | Higher-order modulation RF validation | Pending |
| 13 | MIMO implementation | Pending |
| 14 | Cognitive radio | Pending |
| 15 | Security and networking | Pending |
| 16 | Unified desktop application | Pending |
| 17 | Performance optimization, hardware and research validation | Pending |

## Current status notes

- Phases 0–8 are marked complete.
- Phase 9 is recorded as 70% complete. The remaining work is to be closed against the bidirectional MAC and communication-protocol requirements, including the outstanding integration and hardware evidence.
- Phase 10 is pending as a distinct live video communication phase. Existing multimedia software components and software-only simulations are available, but they do not by themselves prove live video communication over the two USRP B210 devices.
- Phases 11–17 are planned and have not yet been marked complete.

## Validation boundary

Earlier software validation and multimedia codec/transport benchmarks are software evidence only. They do not establish successful over-the-air communication, measured RF performance, higher-order modulation RF qualification, MIMO operation, or live multimedia between the two USRP B210 devices. Hardware-dependent claims must be marked complete only after the corresponding hardware tests have passed.

## Development workflow

Development and repository updates are performed on the primary laptop. The second laptop is used when two-device over-the-air hardware testing is required.

Experimental extensions, including semantic communication, JSCC, digital twins, ISAC and FPGA acceleration, remain research options and are not counted as completed roadmap phases.
