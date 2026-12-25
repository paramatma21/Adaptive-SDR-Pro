# Adaptive-SDR-Pro

AI-driven high-speed bidirectional real-time wireless communication research platform.

Status: Phase 2 foundation in progress. No new RF capabilities are claimed yet.

Development: Windows 11, Python 3.12, GNU Radio 3.10.12, UHD 4.8, C++20, isolated asdr-sdr and asdr-ai environments. Two USRP B210 nodes for later hardware validation. Develop on the personal laptop; use the second laptop only for OTA testing.

See [architecture](docs/ARCHITECTURE.md) and [roadmap](ROADMAP.md). Historical academic implementation is a reference, not a runtime dependency.

## Smoke test

From the repository root in asdr-sdr: `python -m pytest`.

No RF transmission is enabled by this scaffold.
