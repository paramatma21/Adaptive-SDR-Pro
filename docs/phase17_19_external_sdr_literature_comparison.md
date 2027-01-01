# Phase 17.19 — External SDR Literature Comparison

**Scope:** source-backed literature comparison of SDR platforms and published
measurements. This is not an apples-to-apples benchmark against
Adaptive-SDR-Pro. The project has not yet produced physical RF measurements,
so no claim of higher throughput, lower latency or lower packet loss is made.

## Published platform comparisons

### srsRAN versus OpenAirInterface

Alves et al. (2024) experimentally compared srsRAN and OpenAirInterface in a
5G testbed using two USRP B210 radios, two mini-PCs and a commercial 5G
smartphone. The radios were configured for TDD at 3.5 GHz with 20 MHz and
40 MHz channel configurations.

The paper reports the following average SpeedTest downlink rates:

| Configuration | Core network | OpenAirInterface gNB | srsRAN gNB |
|---|---|---:|---:|
| 40 MHz | OAI core | 123.78 Mbps | 59.61 Mbps |
| 40 MHz | Open5GS | 116.19 Mbps | 62.69 Mbps |
| 20 MHz | OAI core | 52.04 Mbps | 17.70 Mbps |
| 20 MHz | Open5GS | 52.63 Mbps | 17.24 Mbps |

The authors report lower average latency for OAI in their tested setup, but
also describe periodic latency spikes. The paper notes differences in
software versions, UE behaviour and configuration, so these results should
be read as measurements of that specific 5G SA testbed rather than universal
platform limits.

**Reference:** R. P. Alves et al., “Experimental comparison of 5G SDR
platforms: srsRAN x OpenAirInterface,” 2024.
https://arxiv.org/abs/2406.01485

### Open5GS + srsRAN + USRP B210

Noviansyah, Aryanti and Soim (2025) evaluated a 5G Standalone system using
Open5GS as the core, srsRAN as the RAN, one USRP B210 and a commercial
smartphone as the UE. Their reported laboratory results were:

| Metric | Published result |
|---|---:|
| Downlink throughput | 55 Mbps |
| Uplink throughput | 15 Mbps |
| Latency | 33 ms |
| Jitter | 8.9 ms |
| Packet loss | 0% |

The authors state that some performance targets were not met and identify
backhaul optimization, multi-UE testing and mobility/handover experiments as
future work.

**Reference:** N. R. Noviansyah, Aryanti and S. Soim, “Implementation and
Evaluation of 5G Standalone Network Using Open5GS, srsRAN, and USRP B210 for
Research Purposes,” *JITE*, vol. 9, no. 1, pp. 139–153, 2025.
DOI: https://doi.org/10.31289/jite.v9i1.15064
Open article: https://ojs.uma.ac.id/index.php/jite/article/view/15064

### USRP B210 hardware capability context

Ettus documents the B210 as a two-channel radio covering 70 MHz–6 GHz, with
up to 56 MHz instantaneous bandwidth and a maximum 61.44 MS/s quadrature
streaming rate. The two integrated RF channels support 2x2 MIMO. These are
device capability figures, not application throughput guarantees.

**Reference:** Ettus Research, “USRP B210 SDR.”
https://www.ettus.com/all-products/ub210-kit/

### SDR driver-level latency context

Laskos, Zubow and Dressler (2025) measured SDR driver/fronthaul round-trip
latency across B210, N210, N310 and X410 devices. Their study reports that
all tested devices met the evaluated 4G/5G C-RAN latency requirement of less
than 500 microseconds; some approached the 25-microsecond one-way O-RAN
target, while none met the stricter 9-microsecond Wi-Fi slot requirement.
Their best reported worst-case RTT was below 65 microseconds on an X410 with
100GbE and optimized transport settings. These are driver-level measurements,
not end-to-end application latency for a multimedia link.

**Reference:** C. Laskos, A. Zubow and F. Dressler, “Latency Analysis of
SDR-based Experimental C-RAN / O-RAN Systems,” 2025.
https://www.tkn.tu-berlin.de/bib/laskos2025latency/laskos2025latency.pdf

## Comparison with Adaptive-SDR-Pro

Adaptive-SDR-Pro is a custom bidirectional point-to-point SDR communication
system. Its software includes a TDD MAC, reliable delivery/ARQ, feedback-gated
adaptive modulation, secure peer sessions, PTT voice, H.264 file-video
transfer, file integrity checks, spectrum scanning and fail-closed cognitive
channel selection.

The latest software CI result is 2,372 passed tests, 197 subtests passed and
43 skipped. The repository also contains a matched in-repository software
comparison between a fixed robust BPSK/repetition baseline and the trained
adaptive ACM model using the same simulated workload and channel. That
comparison is a software simulation, not an RF benchmark.

The external studies above are not directly comparable with this project:

- The srsRAN/OAI study is a cellular 5G SA RAN testbed with a commercial UE;
  Adaptive-SDR-Pro is a custom peer-to-peer link without a 5G core or UE stack.
- The 2025 B210 study measures a 5G SA system using one B210 and a smartphone;
  Adaptive-SDR-Pro targets two peer radios and a different MAC/PHY.
- The driver-latency study measures radio/fronthaul transport RTT, not
  application-level multimedia latency.
- The channel bandwidths, frequencies, sample rates, host machines, protocol
  stacks, RF conditions and traffic workloads differ.

Accordingly, the published numbers are literature context only. They must not
be placed in a direct performance ranking against the project's software
simulation measurements.

## Conclusion and remaining experiment

The literature confirms that B210-based open-source SDR testbeds can support
functional cellular systems and that measured throughput/latency depends
strongly on the complete software stack, radio configuration, host and
transport. It does not establish that Adaptive-SDR-Pro outperforms srsRAN,
OpenAirInterface or other SDR systems.

The remaining external comparison is a matched physical experiment. Once the
two-radio setup is available, record the same payload sizes, test duration,
frequency authorization, sample rate, gains, channel conditions and traffic
patterns. Report goodput, packet error rate, p50/p95 application latency,
retransmissions, CRC success and SHA-256 integrity. Keep software simulation,
published literature and measured RF results in separate result columns.
