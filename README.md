# Adaptive-SDR-Pro

AI-driven bidirectional software-defined radio and wireless communication research platform.

## Project status

**Current roadmap: 18 phases (Phase 0–17).** Software development is completed first; compatible UHD USRP hardware validation is scheduled after the software phases.

| Phase | Description | Software status |
| --- | --- | --- |
| 0–8 | Software foundation, SDR, PHY, OFDM and AI | ✅ Completed |
| 9 | Bidirectional MAC and communication protocols | ✅ Completed |
| 10 | Live video communication | ✅ Completed |
| 11 | Advanced AI controller | ✅ Software completed — 82 tests and 5 subtests passed; 16,000-decision benchmark passed |
| 12 | Higher-order modulation implementation and RF validation | ✅ Software validated — 13 focused tests passed; cumulative suite now 2,088 passed, 237 subtests passed, no skips; B210 RF validation pending |
| 13 | MIMO implementation | 🟡 2x2 baseband and two-channel radio-session bridge implemented; included in passing cumulative software suite; B210 RF validation pending |
| 14 | Cognitive radio | ✅ Multi-frequency scanning, waterfall, external primary-user observations, live MAC SNR/PER feedback, fail-closed decisions and guarded retune/rollback implemented; RF validation pending |
| 15 | Security and networking | ✅ Signed mutual device authentication, directional keys, secure MAC/PHY, replay protection and secure TDD runtime implemented; shared-clock RF validation pending |
| 16 | Unified desktop application | ✅ Single GUI dynamically composes selected UHD device, bidirectional MAC/TDD, feedback-gated ACM, secure sessions, PTT voice, H.264 file video, reliable file transfer and cognitive-radio controls; physical validation pending |
| 17 | Performance optimization, hardware and research validation | ✅ Software milestones implemented through 17.21, including matched internal ACM baseline; latest CI: **2,369 passed, 197 subtests, 43 skipped**; source-backed external literature review complete; direct matched RF comparison and physical RF experiments remain pending |

See [ROADMAP.md](ROADMAP.md) for milestone scope and validation boundaries. See [Phase 17.19 existing SDR platform comparison](docs/phase17_19_existing_sdr_platform_comparison.md) for the feature-level review and fair-benchmark protocol, and [Phase 17.19 external SDR literature comparison](docs/phase17_19_external_sdr_literature_comparison.md) for published benchmark context.

## Phase 14 — Cognitive Radio

Phase 14 software includes IQ energy sensing and occupancy, broadband/narrowband
interference detection, available-channel identification, dynamic frequency
selection, priority-based spectrum allocation, bounded advisory transmission
adaptation, fail-closed primary-user protection, a combined decision engine,
thread-safe dashboard telemetry, and a Tkinter spectrum monitor GUI. The
expanded Phase 14 focused suite passed **38 tests** on 2026-12-31.

See [Phase 14 cognitive radio](docs/phase14_cognitive_radio.md).

## Phase 16 — Unified Desktop Application

**Status: Phase 16 software integration is implemented.** The default launcher discovers compatible UHD devices and builds the communication runtime after the user connects a device and establishes a peer session; it does not hardcode a USRP serial or open hardware at launch.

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
11. Spectrum monitoring dashboard.
12. Real-time channel-quality dashboard.
13. Packet statistics and error monitoring.
14. Connection and session management.
15. Application logging and error handling (implemented; **12 focused tests passed**).
16. Complete integrated application validation (**110 Phase 16 focused tests passed**).

The unified launcher dynamically composes the selected radio session, bidirectional TDD MAC/PHY runtime, signed peer authentication and secure codec (secure mode enabled by default), live compact-ACM modulation driven by accepted receiver reports, PTT/Opus voice, H.264 prerecorded-video transfer, reliable file transfer and multi-frequency spectrum monitoring. The GUI has explicit peer addresses/roles and shared 10 MHz/PPS confirmation; serials are discovered and selected at runtime. Cognitive switching requires a fresh external primary-user JSON observation for every candidate frequency plus measured MAC SNR/SINR and peer ACK/NACK PER; missing or stale inputs fail closed. Retuning pauses MAC traffic and restores the previous RX/TX frequencies if a tune fails. TX is not exposed as a raw GUI action. A software validation PASS does not establish over-the-air hardware qualification.

## Run the unified desktop

From the repository root with Python 3.12, UHD and the project dependencies installed:

```powershell
python apps/unified_desktop.py
```

For PTT audio and H.264 video dependencies, install the optional media extra:

```powershell
python -m pip install -e ".[media]"
```

The app discovers devices at runtime. For a two-radio TDD peer session, connect
a common external 10 MHz/PPS reference to both radios and confirm it in the
radio page. Secure mode requires exchanging public identity files between
peers. Video uses a selected prerecorded file; no webcam is required. The
cognitive-radio input format and fail-closed rules are documented in
[Phase 14 primary-user observations](docs/phase14_primary_user_observation_input.md).

Milestone 16.2 adds the Tkinter unified desktop shell and launcher at `apps/unified_desktop.py`. Milestone 16.3 adds asynchronous UHD device discovery. Milestone 16.5 adds explicit TX/RX IQ stream operations to the radio service; TX is opt-in and streams are never started implicitly. Its focused test suite passed **9 tests in 2.05s**. Milestone 16.6 adds a backend modulation configuration service with manual and feedback-adaptive modes; AI modulation changes require accepted receiver feedback. Milestone 16.7 adds an adapter for the existing feedback-gated AI MAC runtime. Milestone 16.8 adds a live audio service coordinating existing audio capture/playback adapters with injected established voice transmit/receive paths; its 7 focused tests passed as part of the developer-reported **19 passed in 2.08s** across 16.6–16.8. Milestone 16.9 adds a live video service coordinating RGB24 capture, H.264 encoding, existing video MAC transmit callbacks, and the established receive/playout worker. Its 9 focused tests passed in **4.06s**. Milestone 16.10 adds file and generic data transfer over the existing session-scoped MAC fragmentation/reassembly service, with safe filename metadata and SHA-256 verification; 13 focused tests passed. Milestone 16.11 adds a desktop service adapter over the existing cognitive-radio SpectrumMonitor, exposing immutable channel snapshots and counts to the unified application without duplicating RF acquisition; 7 focused tests passed. Milestone 16.12 adds a bounded real-time channel-quality dashboard adapter over accepted MAC receiver feedback, exposing SINR, optional SNR, training EVM, CFO, freshness and rolling summaries; 8 focused tests passed. Milestone 16.13 adds a packet/error telemetry adapter over MAC feedback, reassembly and heartbeat snapshots, exposing ACK/NACK, pending, expiry, checksum, duplicate, rejection, capacity and RTT counters; **8 focused tests passed**. Milestone 16.15 adds a bounded structured application log and error-reporting service, with optional forwarding to a configured standard-library logger and no implicit file creation; **12 focused tests passed**. Milestone 16.16 adds cross-service acceptance tests for discovery, radio/session lifecycle, logging, failure handling and feedback-gated modulation. The 2027-01-01 integration now connects the live MAC peer setup, feedback-gated ACM, PTT/Opus voice, H.264 file video, reliable file transfer and fail-closed cognitive switching to the default unified GUI. Full-project software regression passed 2,369 tests, 197 subtests, with 43 skipped; RF hardware validation remains pending. See [Phase 16.16 integrated validation](docs/phase16_milestone16_16_integrated_validation.md). See [Phase 16.15 application logging](docs/phase16_milestone16_15_logging.md). See [Phase 16.13 packet statistics](docs/phase16_milestone16_13_packet_statistics.md). Milestone 16.14 adds a session coordinator with explicit lifecycle states, unique session IDs after confirmed radio connection, exclusive TX/RX stream control, reverse-order session resource cleanup, and failure reporting; **11 focused tests passed**. See [Phase 16.14 connection and session management](docs/phase16_milestone16_14_session_management.md). See [Phase 16.12 channel-quality dashboard](docs/phase16_milestone16_12_channel_quality.md). See [Phase 16.11 spectrum dashboard integration](docs/phase16_milestone16_11_spectrum_dashboard.md). See [Phase 16.6 modulation configuration](docs/phase16_milestone16_6_modulation_configuration.md), [Phase 16.7 AI controller integration](docs/phase16_milestone16_7_ai_controller.md),  [Phase 16.9 live video communication](docs/phase16_milestone16_9_live_video.md), and [Phase 16.10 file/data transfer](docs/phase16_milestone16_10_file_data_transfer.md). See [Phase 16.2 desktop shell](docs/phase16_milestone16_2_desktop_shell.md), [Phase 16.3 USRP device detection](docs/phase16_milestone16_3_usrp_device_detection.md), and [Phase 16.5 TX/RX integration](docs/phase16_milestone16_5_tx_rx_integration.md).

## Phase 17.1 — End-to-end system performance profiling

Added a reusable profiler and `scripts/profile_end_to_end.py` to measure wall time, process CPU time, Python-traced memory peak, and cumulative function costs around the existing bidirectional multimedia software benchmark. **Validation PASS: 8 focused tests passed in 0.78s; baseline benchmark passed** with 49.26 s wall time, 49.38 s process CPU time, 13.02 MB Python-traced peak memory, and 255.88 kbps aggregate simulated transport goodput. Simulated audio and video each delivered 8/8 units; the H.264 codec round-trip measured 249.79 fps and 32.87 dB PSNR. The benchmark includes simulated MAC/OFDM/TDD transport and independent in-memory Opus/H.264 checks. No capture devices or USRPs are opened. On Windows, run the benchmark through `conda run -n asdr-sdr` to activate native FFmpeg DLL paths. See [Phase 17.1 profiling](docs/phase17_milestone17_1_end_to_end_profiling.md).

## Phase 17.19 — Matched ACM software comparison

Generate a reproducible fixed-robust versus adaptive-ACM comparison using the
same software OFDM/TDD workload, channel seed, SNR, CFO, erasure pattern and
MAC/ARQ configuration:

```powershell
python scripts/phase17_19_comparison.py --output reports/phase17_19_comparison.json
```

The report includes exact delivery, software goodput, p95 application latency,
retransmissions and modulation counts. It compares two configurations within
this repository; it is not an external SDR-platform benchmark or RF result.
External comparisons still require traceable, comparable measurements.

## Phase 15 — Security and Networking

All 13 Phase 15 software milestones are implemented, covering device identity
and trust, authenticated key exchange, AES-256-GCM secure channels, replay
protection, secure MAC packet wrapping, UDP peer discovery/transport, multi-node
registry, and network health monitoring. The focused Phase 15 suite passed
**14 tests**. See [Phase 15 security and networking](docs/phase15_security_networking.md)
for APIs, validation evidence and integration boundaries.

## Phase 9 and 10 software evidence

Phase 9 bidirectional MAC and communication-protocol software, including its cumulative software validation, is complete. See [Phase 9 final validation](docs/phase9_final_validation.md).

The approved Phase 10 software roadmap (10.1–10.20) and cumulative software validation are complete. Multimedia simulation and native Opus/H.264 codec benchmarks are software evidence; they do not prove live multimedia transmission between the two USRP B210 devices.

## Hardware validation boundary

Software PASS does not establish successful over-the-air communication, measured RF performance, higher-order modulation RF qualification, or MIMO operation. Hardware-dependent requirements will be validated with two compatible UHD USRP devices when available; endpoint selection is dynamic and is not tied to fixed serial numbers.

## Development environment

- Windows 11
- Python 3.12
- GNU Radio 3.10.12
- UHD 4.8
- C++20
- Conda environments: `asdr-sdr` and `asdr-ai`
- Two compatible UHD USRP devices for two-device hardware validation (device serials are discovered or selected at runtime)
- Development is performed on the primary laptop; the second laptop is used when over-the-air testing is required.

## Software validation

Latest cumulative software test run (Windows, Python 3.12, `asdr-sdr` environment with CUDA-enabled PyTorch):

- **2,140 passed**
- **237 subtests passed**
- **0 skipped**
- **0 failed**
- Command: `python -m pytest -q -ra -W error`

Reported on 2026-12-31. Phase 14 focused tests separately passed **38 tests** and Phase 15 focused tests passed **14 tests**.

Run the project validation in each supported environment as documented by the relevant phase notes. A software test PASS must not be interpreted as an RF or hardware qualification PASS.

### Optional native multimedia test dependencies

The full multimedia test suite requires PyAV (with FFmpeg/libx264 support) and the native Opus runtime. In the Windows `asdr-ai` Conda environment, install the native Opus DLL and the Python video codec package with:

```powershell
conda install -n asdr-ai -c conda-forge libopus
conda activate asdr-ai
python -m pip install -e ".[ai-test,media-test]"
```

The Opus adapter loads `opus.dll` / `libopus-0.dll` from the active Conda environment's `Library\bin`; do not copy DLLs from another Python environment. PyAV must expose the `libx264` encoder for the native H.264 round-trip tests.

Verify the native dependencies before running the suite:

```powershell
python -c "import av; print('PyAV', av.__version__); print('libx264', any(c.name == 'libx264' for c in av.codecs_available))"
python -c "from adaptive_sdr.multimedia.opus_codec import _load_api; print('Opus', _load_api().version)"
```


Phase 16.4 adds a desktop radio connection/configuration service that reuses `RadioConfig`, `UHDBackend`, and `RadioSession`, binds the selected USRP serial, and leaves TX/RX streams stopped until explicitly started by later session integration. See [Phase 16.4 radio connection](docs/phase16_milestone16_4_radio_connection.md).


## Phase 17.2 — Transmission throughput optimization

**Validation PASS:** 55 focused tests passed in 2.69s across automatic synchronization, frame detection and profiling. The optimized repeated-half CFO/timing detector reduced end-to-end software benchmark wall time from the Phase 17.1 post-membership-optimization baseline of 23.07 s to 20.53 s (about 11.0%); process CPU time was 21.03 s and Python-traced peak memory was 13.03 MB. The detector accounted for 4.06 s cumulative across 132 calls. Simulated MAC/OFDM/TDD aggregate goodput remained 255.88 kbps and both synthetic media streams delivered 8/8 units exactly. These are software simulation/profile results, not measured RF throughput. See [Phase 17.2 transmission throughput optimization](docs/phase17_milestone17_2_transmission_throughput.md).


## Phase 17.3 — Packet-loss reduction

Added configurable deterministic burst-erasure injection to the shared-clock OFDM/TDD simulation and a regression test that erases the same reliable DATA packet on three consecutive attempts, then checks robust retry, exact application delivery, reliable ACK completion and no pending/failed messages. The default simulation retains its prior single-erasure behaviour. **Validation PASS: 6 focused tests passed.** This is software-only recovery evidence, not a measured RF packet-loss reduction. See [Phase 17.3 packet-loss reduction](docs/phase17_milestone17_3_packet_loss_reduction.md).


## Phase 17.4 — Latency optimization

**Validation PASS:** 12 tests passed in 14.02 seconds across the latency, integrated MAC and packet-loss regression suites. The implementation retains 10 ms TDD slots and reduces the simulation guard interval from 1 ms to 0.5 ms while preserving exact delivery. This is software-simulation evidence, not measured B210 RF latency. See [Phase 17.4 latency optimization](docs/phase17_milestone17_4_latency_optimization.md).

## Phase 17.5 — Real-time processing optimization

Implemented a cached PTS/sequence ordering for the bounded decoded-video playout queue. Queue mutations invalidate the cache, and polling now scans only the due prefix, stopping at the first future frame while preserving newest-due-frame selection and catch-up drop accounting. **Validation PASS: 13 tests passed** across video playout and real-time processing regression tests. See [Phase 17.5 real-time processing optimization](docs/phase17_milestone17_5_realtime_processing.md).

## Phase 17.6 — CPU and memory optimization

The shared-clock MAC/OFDM simulation checks delivery state directly in its hot loop instead of repeatedly building report dictionaries and SHA-256 digests on every iteration. **Validation PASS: 18 focused tests passed in 14.32s.** The updated software profile measured 18.93s wall time and 19.45s process CPU time, compared with 20.53s and 21.03s in the previous Phase 17.2 profile (about 7.8% and 7.5% lower, respectively). Python-traced peak memory was 13.02 MB versus 13.03 MB, effectively unchanged. Simulated aggregate goodput was 268.14 kbps, with exact delivery of 8/8 synthetic audio and 8/8 synthetic video units. No USRP hardware or physical media capture was used. See [Phase 17.6 CPU and memory optimization](docs/phase17_milestone17_6_cpu_memory_optimization.md).


## Phase 17.7 — SDR buffer optimization

The TX StreamPump now uses a fixed pool of channel-major complex64 blocks instead of allocating a new array for every submitted block. Caller data is copied into a reusable slot, and the slot is returned after transmission; bounded queue backpressure and copy-on-submit ownership are preserved. **Validation PASS:** 9 focused tests passed in 4.85s. The simulated stream-pump benchmark verified 2,621,440 samples and measured 18.17 MSamples/s TX, 1.03 MSamples/s RX and 0.98 MSamples/s TDD loopback. These are simulated-backend figures, not sustained RF throughput. This does not change UHD device buffer settings. See [Phase 17.7 SDR buffer optimization](docs/phase17_milestone17_7_sdr_buffer_optimization.md).

## Phase 17.8 — AI inference optimization

Optimized the existing receiver-feedback-driven `AdvancedAIController` decision path to reduce temporary allocations in SNR prediction, weighted packet-loss prediction, confidence calculation and modulation candidate selection. Feedback freshness/sequence checks, prediction thresholds, confidence gating, modulation/coding policy and robust BPSK fallback are preserved. **Validation PASS:** 25 tests passed in 7.28s. The 16,000-decision fresh-feedback benchmark measured 0.01770 ms median, 0.02620 ms p95 and 53,358.25 decisions/second, versus the baseline 0.02340 ms, 0.04930 ms and 35,024.91 decisions/second (24.4% lower median latency, 46.9% lower p95 and 52.3% higher throughput). This is software-only optimization, not RF/USRP performance validation. See [Phase 17.8 AI inference optimization](docs/phase17_milestone17_8_ai_inference_optimization.md).


## Phase 17.9 — Multimedia quality optimization

Added timestamp-aligned Opus audio quality measurements (SNR, MSE, peak absolute error and correlation) to the native software self-test, using the existing codec lookahead/warm-up alignment. Existing H.264 RGB24 round-trip PSNR, bitrate, compression and timing metrics remain available. Codec settings and media transport behavior are unchanged. **Validation pending:** focused tests and native Opus/H.264 synthetic-media benchmarks. This is not wireless or B210 RF quality validation. See [Phase 17.9 multimedia quality optimization](docs/phase17_milestone17_9_multimedia_quality_optimization.md).


Phase 17.9 multimedia quality validation: **PASS** — focused suite 36 passed and 53 subtests passed; Opus 100-frame native test correlation 0.9346 and SNR 8.82 dB; H.264 60-frame native test PSNR 32.87 dB and codec round-trip 510.34 fps. Synthetic in-memory codec results only; no RF/B210 link quality claim. See [Phase 17.9 report](docs/phase17_milestone17_9_multimedia_quality_optimization.md).


## Phase 17.10 — Two-USRP UHD device integration

Implemented paired logical endpoint profiles and a per-host UHD service with optional serial pins and dynamic device discovery. Compatible UHD USRPs can be selected without fixed serial numbers; each host opens only its local device. The service validates complementary TX/RX frequencies, sample rates and channel mappings, and keeps TX/RX streams explicit and mutually exclusive. The developer reported **27 focused software tests passed in 2.21s** after the serial-agnostic update. Physical hardware validation is deferred because no USRPs are currently available. This does not establish clock/phase coherence or over-the-air performance. See [Phase 17.10 report](docs/phase17_milestone17_10_two_usrp_b210_integration.md).


## Phase 17.11–17.21 — Software-side implementation

The software-side components for the remaining Phase 17 milestones are implemented: bidirectional in-memory payload validation with SHA-256; software audio/video service and codec integration (existing Phase 16 services); receiver-feedback-gated AI modulation; deterministic 2x2 MIMO baseband validation; synthetic-IQ cognitive-radio validation; bounded software stress measurement; JSONL experiment records; paired-metric comparison; statistical performance analysis; and a final software audit runner.

New components: [Phase 17.11–17.21 software validation report](docs/phase17_milestones17_11_to_17_21_software_validation.md), `adaptive_sdr.research.validation`, `scripts/phase17_research_validation.py`, and `tests/test_phase17_research_validation.py`.

**Software status: PASS.** GitHub Actions full-suite validation passed **2,369 tests, 197 subtests, with 43 skipped**. Phase 17.19 now includes a matched in-repository robust-versus-adaptive ACM/MAC-PHY software benchmark using the same workload and simulated channel. This is not a physical RF comparison. A source-backed external SDR literature review is documented in `docs/phase17_19_external_sdr_literature_comparison.md`; a direct matched physical RF comparison remains pending. Physical two-USRP bidirectional RF, live audio/video over RF, adaptive modulation under real receiver feedback, MIMO synchronization/calibration, live cognitive-radio spectrum validation and sustained RF stress remain hardware validation items.
