# Project Roadmap

## Completed

- [x] **Phase 0 — Repository backup and cleanup**
- [x] **Phase 1 — Software setup and local functional verification**
- [x] **Phase 2 — Architecture, package structure, interfaces, environment records and smoke tests**
- [x] **Phase 3 — Persistent SDR engine**
- [x] **Phase 4 — Analog and digital modulation**
- [x] **Phase 5 — Synchronization, equalization and forward error correction**
- [x] **Phase 6 — OFDM and bidirectional medium-access control**
- [x] **Phase 7 — High-speed multimedia transport and resumable files**
- [x] **Phase 8 — AI channel analysis, modulation recognition and adaptive modulation/rate control**
- [x] **Phase 9 — Bidirectional MAC, reliability, feedback, flow control and integrated link simulation**
- [x] **Phase 10 — Real-time bidirectional multimedia software (20 milestones)**

### Phase 10 implementation milestones

1. [x] 10.1 Unified real-time multimedia architecture
2. [x] 10.2 Audio and video device and codec detection
3. [x] 10.3 Audio capture and playback
4. [x] 10.4 Low-latency Opus audio compression
5. [x] 10.5 Push-to-talk walkie-talkie
6. [x] 10.6 Audio jitter buffering and packet-loss concealment
7. [x] 10.7 Bidirectional live voice simulation
8. [x] 10.8 Synthetic and prerecorded video sources
9. [x] 10.9 Live screen capture and sharing
10. [x] 10.10 Low-latency H.264 video encoding and decoding
11. [x] 10.11 Keyframe recovery after packet loss
12. [x] 10.12 Video packetization and reassembly
13. [x] 10.13 Video buffering and frame scheduling
14. [x] 10.14 Audio-video synchronization
15. [x] 10.15 Adaptive multimedia bitrate control
16. [x] 10.16 AI-controlled resolution and frame rate
17. [x] 10.17 Simultaneous voice, video and data prioritization
18. [x] 10.18 Integrated bidirectional multimedia streaming simulation
19. [x] 10.19 Latency, throughput, jitter and video-quality benchmarking
20. [x] 10.20 Final cumulative software validation

Phase 10's final cumulative software validation was confirmed by the project owner after the complete test suites ran in both `asdr-sdr` and `asdr-ai`, followed by the native Opus/H.264 benchmark. The software validation did not use USRP hardware.

## Planned

- [ ] **Phase 11 — Cognitive radio and networking**
- [ ] **Phase 12 — Security and unified desktop application**
- [ ] **Phase 13 — USRP hardware validation and optimization**

## Validation boundary

The Phase 0–10 PASS is a software-validation result. It does not claim over-the-air qualification, measured RF performance, or successful live multimedia transmission between the two USRP B210 devices. Phase 10.18 uses deterministic synthetic media units in a bidirectional transport simulation; native Opus and H.264 codec quality/performance are measured in separate in-memory benchmark legs. Hardware validation remains planned for Phase 13.

Experimental semantic communication, JSCC, digital twins, ISAC and FPGA acceleration remain research extensions, subject to feasibility and hardware constraints.
