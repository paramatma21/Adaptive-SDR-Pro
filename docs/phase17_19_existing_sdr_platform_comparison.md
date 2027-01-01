# Phase 17.19 — Comparison with Existing SDR Platforms

**Review date:** 2027-01-01  
**Comparison type:** source-backed qualitative platform comparison plus a separate matched in-repository software benchmark.  
**Not claimed:** a quantitative performance ranking or measured RF superiority.

## 1. Scope and fair-comparison rule

Adaptive-SDR-Pro is a research prototype for an adaptive, bidirectional,
packet-based SDR multimedia link. It combines a custom PHY/MAC/TDD path,
feedback-gated adaptive modulation, authenticated packet transport, audio,
video and file services, cognitive-radio controls, and a single desktop
application.

The comparison targets are not identical products:

- GNU Radio is a general-purpose SDR signal-processing toolkit and flowgraph
  framework. It can run with RF hardware or with generated/recorded samples.
- srsRAN Project (now transitioned to the OCUDU project) is a standards-based
  cellular RAN implementation, not a generic multimedia-link application.
- OpenAirInterface (OAI) is an open-source cellular RAN/UE and core-network
  ecosystem, with 4G/5G standards and research/deployment goals.

A raw throughput comparison between these platforms and this repository would
be misleading unless radio models, host CPU, sample rate/bandwidth, channel,
antenna configuration, protocol mode, traffic, measurement points and software
versions are matched. The public feature pages do not provide a single common
test dataset for such a comparison. Therefore this document records verified
platform scope and architectural differences; it does not invent competitor
latency, throughput, packet-loss or power measurements.

## 2. Source-backed platform comparison

| Dimension | Adaptive-SDR-Pro | GNU Radio | srsRAN Project / OCUDU | OpenAirInterface |
|---|---|---|---|---|
| Primary purpose | Adaptive packet-based SDR multimedia research link | Reusable signal-processing toolkit and flowgraph framework | Standards-based 4G/5G cellular RAN software | Standards-based 4G/5G RAN, UE and core research/deployment ecosystem |
| Protocol scope | Custom packet MAC, scheduled TDD, ARQ, feedback and multimedia services | Provides signal-processing blocks and runtime; application protocol is composed by the developer | Cellular CU/DU and full L1/L2/L3 RAN stack | Cellular gNB/UE and core-network stack |
| RF / hardware role | UHD radio session and timed burst adapter implemented; physical qualification pending | Connects to external RF hardware or can run in software/simulation | Portable cellular RAN implementation intended for supported compute/radio platforms | COTS hardware and software RF simulation/prototyping/deployment paths |
| Adaptation | Compact-ACM profile chosen from accepted receiver feedback; robust fallback when feedback is unavailable | Blocks and flowgraphs are programmable; no project-specific adaptive-MAC claim is inferred here | Cellular link adaptation belongs to the standards-based RAN stack; no direct like-for-like test was run | 5G/LTE link adaptation and radio procedures belong to the standards-based stack; no direct like-for-like test was run |
| MIMO | 2×2 baseband implementation and two-channel radio-session bridge; RF validation pending | MIMO can be assembled from processing blocks and hardware-specific flows | Multi-layer cellular operation is part of the platform | Multi-layer 5G/UE features are documented |
| Multimedia application | PTT/Opus voice, H.264 prerecorded-video path, reliable file/data transfer in one desktop app | Multimedia can be constructed from flowgraph blocks; no equivalent integrated application comparison was run | Cellular user-plane transports IP; not the same application-level multimedia workflow | Cellular user-plane transports IP; not the same application-level multimedia workflow |
| Security | Signed peer authentication, directional session keys, AES-GCM packet protection and replay checks | Security is application/flowgraph-specific; not scored | Cellular authentication/security follows the relevant cellular standards and implementation | Cellular authentication/security follows the relevant cellular standards and implementation |
| Cognitive radio | Multi-frequency scan, external primary-user observations, measured peer ACK/NACK PER and receiver SNR/SINR, fail-closed switch/rollback | Spectrum sensing can be assembled using signal-processing blocks; no common policy benchmark was run | Cellular spectrum/resource control is standards and deployment specific | RAN resource management and spectrum-related features are cellular-standard specific |
| User interface | One Tkinter desktop app for radio, peer link, AI, media, files, spectrum and telemetry | GNU Radio Companion provides a visual flowgraph editor | Console/configuration tools and documented Grafana metrics interfaces | Project-specific tools, logs, simulators and monitoring |
| Evidence in this repository | Python software CI and matched software simulation; no physical RF result yet | Official project documentation reviewed; no GNU Radio benchmark run in this project | Official documentation reviewed; no OCUDU/srsRAN benchmark run in this project | Official documentation reviewed; no OAI benchmark run in this project |

**Interpretation:** the project is not intended to replace GNU Radio as a general
signal-processing toolkit or srsRAN/OAI as standards-based cellular stacks.
Its research contribution is the integration of adaptive packet-level
multimedia communication, feedback-gated modulation, secure peer transport
and cognitive-radio controls in one custom SDR application.

## 3. Matched internal benchmark

The repository includes `run_adaptive_baseline_comparison()` and the
Phase 17.19 report runner. It compares:

- Baseline: fixed robust BPSK/repetition profile.
- Candidate: trained compact adaptive-ACM profile set.
- Identical conditions: message workload, MAC/ARQ, TDD schedule, channel seed,
  SNR, CFO and packet-erasure pattern.
- Reported metrics: delivered-message exactness, software goodput, p95
  application latency, DATA frame count, retransmissions and modulation/coding
  profile counts.

This is a controlled comparison between two configurations of this repository.
It is software simulation, not a comparison with external SDR platforms and
not RF throughput. The report explicitly marks `rf_used=false`.

Run it from the repository root:

```powershell
python scripts/phase17_research_validation.py --iterations 100
```

The output includes the full matched baseline/candidate metric sets and
percentage changes where a non-zero baseline permits a valid calculation.

## 4. Reproducible external comparison protocol

A future quantitative GNU Radio, OCUDU/srsRAN or OAI comparison must use the
same or demonstrably equivalent:

1. Host CPU model, core allocation, OS, compiler/runtime and software versions.
2. USRP model, firmware/UHD version, RF front-end, antenna, cable/attenuation
   and reference-clock arrangement.
3. Center frequency, occupied bandwidth, sample rate, TX/RX gain and power.
4. Channel conditions, distance or conducted attenuation, interference and
   SNR measurement method.
5. Payload sizes, traffic mix, bidirectional load, packet sizes and offered rate.
6. Warm-up, run duration, repetitions and confidence/statistical reporting.
7. Measurement boundaries for goodput, one-way latency, packet-error rate,
   CPU, memory and power.
8. Security mode, FEC, MIMO layers, modulation and retransmission policy.

Record raw data, configuration files, software commits, instrument calibration
and timestamps. The repository's provenance-aware benchmark dataset validator
requires source URLs, scenario labels, versions, timestamps, units and
higher/lower-is-better declarations, and rejects mismatched comparisons.

## 5. Conclusions and status

- The source-backed qualitative comparison is complete.
- The matched internal fixed-robust vs adaptive-ACM software comparison is
  executable and included in the Phase 17.19 runner.
- No external platform's measured performance is copied or presented as a
  project measurement.
- Quantitative comparison against GNU Radio, OCUDU/srsRAN or OAI remains
  pending a common experimental setup and reproducible measurements.
- Physical RF validation remains pending until compatible radios and the
  required shared reference/measurement setup are available.

## 6. Primary references

1. GNU Radio, *What Is GNU Radio*:
   https://wiki.gnuradio.org/index.php/Guided_Tutorial_Introduction
2. srsRAN Project, *Project Documentation*:
   https://docs.srsran.com/projects/project/en/latest/index.html
3. Software Radio Systems, *srsRAN Project is now OCUDU*:
   https://www.srsran.com/
4. OpenAirInterface, *RAN*:
   https://openairinterface.org/ran/
5. Ettus Research, *USRP Device Synchronization*:
   https://files.ettus.com/manual/page_sync.html

The GNU Radio source describes a modular signal-processing toolkit and
flowgraph model. The srsRAN documentation describes a 3GPP/O-RAN compliant
cellular CU/DU stack; the current SRS website announces the transition to
OCUDU. OAI describes its 5G RAN/UE and 4G/LTE stack, including software RF
simulation. Ettus documents the external 10 MHz/PPS and timed-stream
requirements relevant to multi-USRP synchronization.
