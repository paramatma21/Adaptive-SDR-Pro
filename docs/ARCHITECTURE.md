# Approved architecture

## Boundaries

- hardware: persistent UHD sessions, device discovery, streaming, calibration and bounded IQ buffers.
- phy: analog AM/FM/PM/SSB; ASK/OOK/FSK/GFSK/MSK/GMSK; PSK and QAM including experimental high orders; synchronization, equalization, coding, OFDM/OFDMA/SC-FDMA, DSSS/FHSS/CSS/OTFS, MIMO.
- mac: versioned framing, scheduling, selective repeat, ARQ/HARQ, feedback and flow control.
- intelligence: datasets, training, channel prediction, modulation adaptation, contextual bandits, reinforcement learning, neural receivers, online learning and MIMO/network optimization. Compare against deterministic baselines. Keep GPU training separate from SDR runtime; use versioned messages for integration.
- multimedia: files, messaging, Opus voice/PTT, video, screen sharing. Prioritize latency-sensitive traffic; support resumable chunked files.
- cognitive_radio: sensing and authorized spectrum selection.
- networking: bidirectional sessions and routing research.
- security: authenticated key exchange and authenticated encryption; no custom cryptography.
- gui: unified node application with TX/RX and measured status.
- native: C++20 hot paths after profiling.

## Engineering rules

Use bounded in-memory streaming, explicit sample rates and units, deterministic simulations, reproducible datasets and versioned protocols. Avoid per-packet UHD process startup and disk IQ capture in the live path. Start with TDD; FDD requires isolation validation. Keep RF disabled until explicit configuration and authorized hardware tests. Never directly connect TX to RX without appropriate attenuation. Measure payload goodput, BER/PER, latency, jitter, CPU/GPU usage, underflows and overflows. Distinguish proposed, simulated and hardware-verified features. No performance target is a measured result.

## Interface direction

Hardware transports complex IQ; PHY maps bits and symbols; MAC transports validated packets; multimedia consumes byte streams; intelligence consumes timestamped telemetry and proposes bounded link settings. Exact wire schemas and implementation choices will be reviewed before implementation.
