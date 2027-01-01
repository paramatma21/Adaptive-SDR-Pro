# Project Roadmap

## Current roadmap: 18 phases (Phase 0–17)

Software development is completed phase-by-phase first. Two-device UHD USRP hardware and over-the-air validation will be performed after the software work across the roadmap is complete. Device serials are selected dynamically; no fixed serial numbers are required.

| Phase | Description | Software status |
| --- | --- | --- |
| 0–8 | Software foundation, SDR, PHY, OFDM and AI | ✅ Completed |
| 9 | Bidirectional MAC and communication protocols | ✅ Completed |
| 10 | Live video communication | ✅ Completed |
| 11 | Advanced AI controller | ✅ Software completed — controller/MAC/TDD/media integration; 82 tests and 5 subtests passed; 16,000-decision benchmark passed |
| 12 | Higher-order modulation implementation and RF validation | ✅ Software integration validated — 13 focused tests passed; cumulative suite 2,088 passed, 237 subtests passed, 0 skipped; real B210 RF validation pending |
| 13 | MIMO implementation | 🟡 2x2 baseband algorithms and two-channel RadioSession bridge implemented; included in the passing cumulative software suite; B210 RF validation pending |
| 14 | Cognitive radio | ✅ Multi-frequency scan/waterfall, complete fresh primary-user observations, live MAC SNR/PER, fail-closed decisions, active-radio switching and retune rollback implemented; RF validation pending |
| 15 | Security and networking | ✅ Signed mutual peer authentication, directional session keys, encrypted MAC/PHY packets, replay protection and secure TDD/UHD endpoint composition implemented; shared-clock RF validation pending |
| 16 | Unified desktop application | ✅ Default launcher dynamically composes selected UHD radio, authenticated peer MAC/TDD, feedback-gated ACM, PTT voice, H.264 file video, reliable file transfer and cognitive-radio controls; software integration tests pass; RF validation pending |
| 17 | Performance optimization, hardware and research validation | ✅ Software-side milestones implemented, including matched fixed-robust vs adaptive-ACM benchmark and stress/profile analysis; external SDR comparisons and physical RF experiments remain pending |

## Latest cumulative software validation

The latest full-suite GitHub Actions result is recorded in the project README
and the Phase 16/17 validation documents. It is Python 3.12 software CI using
fake backends where hardware interfaces are involved. Native media and optional
AI tests may be skipped when their dependencies are unavailable. Passing
software tests do not establish physical RF performance or media quality.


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

## Phase 17 — Performance Optimization, Hardware and Research Validation

### 17.1 End-to-end system performance profiling

Implemented `adaptive_sdr.multimedia.profiling.profile_callable` and `scripts/profile_end_to_end.py`. **Validation PASS: 8 focused tests passed in 0.78s; baseline captured** with 49.26 s wall time, 49.38 s process CPU time, 13.02 MB Python-traced peak memory and 255.88 kbps aggregate simulated transport goodput. Audio and video each delivered 8/8 units; H.264 codec round-trip measured 249.79 fps and 32.87 dB PSNR. The benchmark covers simulated bidirectional MAC/OFDM/TDD transport and separate in-memory native Opus/H.264 checks. It does not open media capture devices or USRPs. On Windows, use `conda run -n asdr-sdr` for the benchmark so native FFmpeg DLL paths are activated. See [Phase 17.1 profiling](docs/phase17_milestone17_1_end_to_end_profiling.md).

### 17.2 Transmission throughput optimization

Implemented and validated a receive-synchronization optimization in `adaptive_sdr.phy.automatic_sync`: replaced the 17-hypothesis full-buffer CFO sweep with vectorized repeated-half training correlation, local frame-boundary refinement, CFO estimation and matched-correlation verification. Existing frame format, modulation, FEC and MAC behaviour are unchanged. **Validation PASS: 55 focused tests passed in 2.69s.** End-to-end software profiling wall time fell from 23.07 s to 20.53 s (about 11.0%); CPU time was 21.03 s and Python-traced peak memory 13.03 MB. Simulated transport goodput remained 255.88 kbps, with audio and video each delivering 8/8 synthetic units exactly. This is software profiling evidence, not RF throughput validation. See [Phase 17.2 transmission throughput optimization](docs/phase17_milestone17_2_transmission_throughput.md).

### 17.3 Packet-loss reduction

Added configurable deterministic consecutive erasures for the same reliable DATA packet in the shared-clock OFDM/TDD simulation. The new regression scenario drops the first three attempts, then checks robust retry, exact delivery of all application messages, reliable acknowledgement and no pending/failed reliable messages. The default simulation's existing one-erasure scenario is unchanged. **Validation PASS: 6 focused tests passed.** This is software recovery stress evidence, not a measured RF packet-loss reduction. See [Phase 17.3 packet-loss reduction](docs/phase17_milestone17_3_packet_loss_reduction.md).

Phase 17.7 SDR TX buffer-pool optimization is implemented and software-validated: **9 focused tests passed in 4.85s**. The simulated stream-pump benchmark verified 2,621,440 samples and measured 18.17 MSamples/s TX, 1.03 MSamples/s RX and 0.98 MSamples/s TDD loopback. These simulated-backend figures are not sustained RF throughput. Software optimization and research measurements must remain distinct from the later two-USRP over-the-air validation; simulated results must not be reported as RF performance.

## Phase 16 — Unified Desktop Application

**Status: Phase 16 software integration is implemented. The default unified launcher composes the selected radio session with live MAC/TDD, authenticated peer setup, feedback-gated AI, media/file adapters and cognitive-radio controls after explicit user configuration.**

1. Unified desktop application architecture.
2. Application interface design.
3. USRP device detection.
4. Device connection and configuration.
5. Transmitter and receiver integration.
6. Modulation configuration interface.
7. AI controller integration.
8. Live audio communication interface.
9. Live video communication interface.
10. File and data transfer interface.
11. Spectrum monitoring dashboard (implemented; 7 focused tests passed).
12. Real-time channel-quality dashboard (implemented; 8 focused tests passed).
13. Packet statistics and error monitoring (implemented; 8 focused tests passed).
14. Connection and session management (implemented; **11 focused tests passed**). 15. Application logging and error handling (implemented; **12 focused tests passed**).
15. Application logging and error handling (implemented; **12 focused tests passed**).
16. Complete integrated application validation (**110 Phase 16 focused tests passed**).

The default launcher discovers devices without opening hardware, then constructs the selected UHD-backed MAC/TDD runtime after explicit peer setup. It attaches the live compact-ACM feedback view, reliable file transfer, and optional PTT voice/H.264 video services to that MAC session. Cognitive switching consumes complete external primary-user observations and fresh receiver SNR/PER, fails closed when evidence is missing, and guards retuning with rollback. TX is not exposed as a raw GUI operation. A software validation PASS does not establish over-the-air hardware qualification.

Milestone 16.16 adds cross-service acceptance tests covering discovery, radio/session lifecycle, logging, failure handling and feedback-gated modulation. The 2027-01-01 integration now connects the live MAC peer setup, feedback-gated ACM, PTT/Opus voice, H.264 file video, reliable file transfer and fail-closed cognitive switching to the default unified GUI. Full-project software regression passed 2,369 tests, 197 subtests, with 43 skipped; RF hardware validation remains pending. See [Phase 16.16 integrated validation](docs/phase16_milestone16_16_integrated_validation.md). Milestone 16.2 adds the Tkinter unified desktop shell and launcher at `apps/unified_desktop.py`. See [Phase 16.2 desktop shell](docs/phase16_milestone16_2_desktop_shell.md). Milestone 16.3 adds asynchronous UHD device discovery; see [Phase 16.3 USRP device detection](docs/phase16_milestone16_3_usrp_device_detection.md). Milestone 16.4 adds the reusable radio connection/configuration service; its 5 focused tests passed as part of the 16-test Phase 16.1–16.4 run. See [Phase 16.4 radio connection](docs/phase16_milestone16_4_radio_connection.md). Milestone 16.5 adds explicit TX/RX IQ stream operations with TX opt-in; the developer reported **9 focused tests passed in 2.05s**. See [Phase 16.5 TX/RX integration](docs/phase16_milestone16_5_tx_rx_integration.md). Milestone 16.6 adds validated manual/feedback-adaptive modulation configuration with receiver-feedback gating; milestone 16.7 adds an adapter for the existing feedback-gated AI runtime. Milestone 16.8 adds a backend live-audio coordinator over existing audio capture/playback and voice pipeline callbacks; its 7 tests passed in the developer-reported **19 passed in 2.08s** across milestones 16.6–16.8. Milestone 16.9 adds a live-video coordinator over existing RGB24 sources, H.264 encoding, video MAC transmit callback, and VideoPlaybackWorker receive/playout pipeline. Its 9 focused tests passed in **4.06s**. Milestone 16.10 adds file and generic data transfer over the established MAC fragmentation/reassembly service, with SHA-256 verification and safe filename metadata; its 13 focused tests passed. Milestone 16.11 adds a desktop service adapter over the existing cognitive-radio SpectrumMonitor, publishing immutable channel snapshots for presentation without adding another RF acquisition loop; its 7 focused tests passed. Milestone 16.12 adds bounded rolling channel-quality telemetry over accepted MAC receiver feedback, including SINR, optional SNR, training EVM, CFO and freshness; 8 focused tests passed. See [Phase 16.12 channel-quality dashboard](docs/phase16_milestone16_12_channel_quality.md). Milestone 16.13 adds a packet/error telemetry adapter over existing MAC feedback, reassembly and heartbeat snapshots; **8 focused tests passed**. See [Phase 16.13 packet statistics](docs/phase16_milestone16_13_packet_statistics.md). Milestone 16.14 adds the desktop connection/session lifecycle coordinator, explicit TX/RX session control, unique session IDs, and ordered resource cleanup; **11 focused tests passed**. See [Phase 16.14 connection and session management](docs/phase16_milestone16_14_session_management.md). See [Phase 16.10 file/data transfer](docs/phase16_milestone16_10_file_data_transfer.md) and [Phase 16.11 spectrum dashboard integration](docs/phase16_milestone16_11_spectrum_dashboard.md). See [Phase 16.9 live video communication](docs/phase16_milestone16_9_live_video.md). See [Phase 16.6 modulation configuration](docs/phase16_milestone16_6_modulation_configuration.md) and [Phase 16.7 AI controller integration](docs/phase16_milestone16_7_ai_controller.md).

## Phase 14 — Cognitive Radio

The Phase 14 software architecture now includes multi-frequency scanning, bounded waterfall history, GUI-based advisory selection, a desktop scan/decision/retune action, and fresh timestamped receiver-feedback gating. Actual receiver/primary-user providers and the retune callback must be bound to the active session before live operation:
energy sensing and occupancy, broadband/narrowband interference indicators,
candidate-channel identification, dynamic selection, priority-based spectrum
allocation, bounded advisory transmission adaptation, fail-closed primary-user
protection, combined decision engine, and thread-safe dashboard telemetry.
The Tkinter spectrum monitor GUI accepts a comma-separated frequency allow-list, sequentially retunes the UHD receiver, acquires IQ samples, and renders a bounded waterfall view. The unified desktop monitor exposes a scan/select/switch action when the cognitive-radio service is injected. It acquires IQ samples through the UHD receive
backend and displays spectrum, occupancy and interference indicators. The
expanded Phase 14 focused test suite passed **38 tests** on 2026-12-31.
Software implementations for 14.1–14.12 are present; current regression validation is pending and live provider binding must be completed in the deployed runtime. 14.13 remains a physical two-USRP validation milestone.

## Remaining software work

- Phase 12: higher-order modulation software implementation and software validation are complete; real B210 RF qualification remains pending.
- Phase 13: 2x2 MIMO baseband primitives and a two-channel RadioSession PHY bridge are implemented and included in the passing cumulative software suite. Cross-device synchronization, RF calibration, complete OFDM/MAC multimedia integration, and B210 over-the-air validation remain pending.
- Phase 14: software milestones 14.1–14.12 implemented; 38 focused tests passed.
- Phase 15: all 13 security and networking software milestones implemented; 14 focused tests passed; included in the passing cumulative suite.
- Phase 16: unified desktop application.
- Phase 17: software performance optimization and research validation.

## Hardware validation boundary

Do not mark RF or hardware-dependent requirements complete based only on software simulation. After the software phases are complete, validate the relevant functions with the two USRP B210 devices, including live bidirectional communication, higher-order modulation RF performance, MIMO, cognitive-radio operation where applicable, and full-system performance.

## Development workflow

Development and repository updates are performed on the primary laptop. The second laptop is used when two-device over-the-air hardware testing is required.

Experimental extensions, including semantic communication, JSCC, digital twins, ISAC and FPGA acceleration, remain research options and are not counted as completed roadmap phases.


### 17.4 Latency optimization

**Validation PASS:** 12 tests passed in 14.02 seconds across the latency, integrated MAC and packet-loss regression suites. The implementation retains 10 ms TDD slots and reduces the simulation guard interval from 1 ms to 0.5 ms while preserving exact delivery. This is software-simulation evidence, not measured B210 RF latency. See [Phase 17.4 latency optimization](docs/phase17_milestone17_4_latency_optimization.md).

### 17.5 Real-time processing optimization

Implemented cached PTS/sequence ordering for the bounded decoded-video playout queue. Queue mutations invalidate the ordering cache; polling scans only the due prefix and stops at the first future frame while preserving newest-due-frame selection and catch-up drop accounting. **Validation PASS: 13 tests passed** across video playout and real-time processing regression tests. See [Phase 17.5 real-time processing optimization](docs/phase17_milestone17_5_realtime_processing.md).

### 17.6 CPU and memory optimization

The shared-clock MAC/OFDM simulation now checks exact delivery state directly in its hot loop, avoiding repeated allocation of report dictionaries and repeated SHA-256 digest generation. **Validation PASS: 18 focused tests passed in 14.32s.** The updated software profile measured 18.93s wall time and 19.45s process CPU time, compared with 20.53s and 21.03s in the previous Phase 17.2 profile (about 7.8% and 7.5% lower, respectively). Python-traced peak memory was 13.02 MB versus 13.03 MB, effectively unchanged. Simulated aggregate goodput was 268.14 kbps, with exact delivery of 8/8 synthetic audio and 8/8 synthetic video units. No USRP hardware or physical media capture was used. See [Phase 17.6 CPU and memory optimization](docs/phase17_milestone17_6_cpu_memory_optimization.md).


### 17.7 SDR buffer optimization

The TX StreamPump now uses a fixed pool of channel-major complex64 blocks instead of allocating a new array for every submitted block. Caller data is copied into a reusable slot, and the slot is returned after transmission; bounded queue backpressure and copy-on-submit ownership are preserved. **Validation PASS:** 9 focused tests passed in 4.85s. The simulated stream-pump benchmark verified 2,621,440 samples and measured 18.17 MSamples/s TX, 1.03 MSamples/s RX and 0.98 MSamples/s TDD loopback. These simulated-backend figures are not sustained RF throughput. This does not change UHD device buffer settings. See [Phase 17.7 SDR buffer optimization](docs/phase17_milestone17_7_sdr_buffer_optimization.md).

### 17.8 AI inference optimization

Optimized the existing `AdvancedAIController` hot decision path to reduce temporary allocations during SNR prediction, weighted packet-loss prediction, confidence calculation and modulation candidate selection. The implementation preserves receiver-feedback freshness and sequence checks, existing prediction thresholds, confidence gating, modulation/coding policy, and robust BPSK fallback. **Validation PASS:** 25 tests passed in 7.28s. The 16,000-decision fresh-feedback benchmark measured 0.01770 ms median, 0.02620 ms p95 and 53,358.25 decisions/second, compared with baseline values of 0.02340 ms, 0.04930 ms and 35,024.91 decisions/second. This represents 24.4% lower median latency, 46.9% lower p95 latency and 52.3% higher decision throughput. Software-only; no RF/USRP performance is implied. This is software-only optimization, not RF/USRP performance validation. See [Phase 17.8 AI inference optimization](docs/phase17_milestone17_8_ai_inference_optimization.md).


### 17.9 Multimedia quality optimization

Added objective timestamp-aligned Opus PCM quality metrics to the native software self-test: SNR, MSE, peak absolute error and aligned correlation. Existing H.264 RGB24 round-trip PSNR, encoded bitrate, compression ratio and codec timing measurements are included in the quality review. No codec bitrate/preset defaults or live transport behavior were changed. **Validation pending:** run focused tests and native Opus/H.264 synthetic-media benchmarks. This does not establish wireless multimedia quality or B210 RF performance. See [Phase 17.9 multimedia quality optimization](docs/phase17_milestone17_9_multimedia_quality_optimization.md).


### 17.9 Multimedia quality optimization — PASS

Focused tests: **36 passed, 53 subtests passed**. Opus native synthetic test: 0.9346 aligned correlation, 8.82 dB SNR. H.264 native synthetic test: 32.87 dB PSNR, 510.34 fps codec round-trip. These are software codec results, not wireless/RF hardware validation. [Validation report](docs/phase17_milestone17_9_multimedia_quality_optimization.md).


### 17.10 Two-USRP UHD device integration — software integration and focused tests PASS; physical validation pending

Added paired logical endpoint profiles and a per-host `TwoB210LinkService` with optional serial pins and dynamic UHD discovery. Any compatible UHD USRP can be selected at runtime; no fixed hardware serial is required. Each host opens only its local device and validates complementary TX/RX frequency/sample-rate pairs and channel mapping. The non-transmitting preflight reports the dynamically discovered local serial and UHD readback. The service does not establish external clock/PPS synchronization or RF phase coherence. **Software status: PASS** — 27 focused device/link tests passed after the serial-agnostic update. Physical device preflight and over-the-air validation are deferred because no USRPs are currently available. No RF performance result is claimed. See [Phase 17.10 UHD device integration](docs/phase17_milestone17_10_two_usrp_b210_integration.md).

### 17.11–17.21 Software-side implementation

The remaining Phase 17 software-side implementation is committed. It includes bidirectional in-memory payload validation with SHA-256 integrity; software audio/video service and codec integration; receiver-feedback-gated adaptive modulation; deterministic 2x2 MIMO baseband validation; synthetic-IQ cognitive-radio sensing and fail-closed policy validation; bounded software stress measurement; timestamped JSONL experiment records; metric comparison helpers; statistical performance analysis; and a repeatable final software audit runner.

New files:
- `src/adaptive_sdr/research/validation.py`
- `src/adaptive_sdr/research/__init__.py`
- `scripts/phase17_research_validation.py`
- `tests/test_phase17_research_validation.py`
- [Phase 17.11–17.21 software validation report](docs/phase17_milestones17_11_to_17_21_software_validation.md)

**Software status: PASS.** GitHub Actions full-suite validation passed **2,369 tests, 197 subtests, with 43 skipped**. Phase 17.19 includes a matched internal robust-versus-adaptive ACM/MAC-PHY software comparison using the same workload and simulated channel. The 17.11 duplex test remains an in-memory software link; audio/video and AI use software integration paths; MIMO uses simulated baseband; cognitive-radio uses synthetic IQ; and stress results are software workload measurements. External SDR-platform comparison remains pending comparable published or measured data. Physical bidirectional RF, live audio/video, real-feedback adaptive modulation, MIMO synchronization/calibration, live spectrum validation and sustained RF stress remain hardware validation items.


