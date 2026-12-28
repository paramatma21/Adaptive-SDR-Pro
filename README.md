# Adaptive-SDR-Pro

AI-driven bidirectional software-defined radio and wireless communication research platform.

## Project status

**Current roadmap: 18 phases (Phase 0–17).**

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

See [ROADMAP.md](ROADMAP.md) for the current phase descriptions and validation boundaries.

## Important validation distinction

Previous cumulative software tests and multimedia codec/transport benchmarks passed for their documented software scope. Those results do not establish successful over-the-air communication, live video between the two USRP B210 devices, higher-order modulation RF qualification, or MIMO operation. Phase 9 remains at 70%, and Phase 10 live video communication is pending in the current 18-phase roadmap.

## Development environment

- Windows 11
- Python 3.12
- GNU Radio 3.10.12
- UHD 4.8
- C++20
- Conda environments: `asdr-sdr` and `asdr-ai`
- Two USRP B210 devices for two-device hardware validation
- Development is performed on the primary laptop; the second laptop is used when over-the-air testing is required.

## Software validation

From the repository root, with the project source on `PYTHONPATH`, run:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest -q -rs
```

Run the project validation in each supported environment as documented by the relevant phase notes. A software test PASS must not be interpreted as an RF or hardware qualification PASS.
