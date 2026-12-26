# Phase 9.1 — Unified MAC architecture

The first Phase 9 milestone implements immutable local service
contracts and a working baseband boundary to the existing advanced
OFDM PHY. Phase 0–8 code remains unchanged. The interface deliberately
does not send RF, implement a new wire header, or claim a reliable
bidirectional link before the later Phase 9 milestones.

## Layer boundaries

```text
Application (image / voice / video / file)
      ServiceRequest / ServiceIndication / ServiceStatus
                    |
          Stateful MAC endpoint (future)
     admission + addressing + ARQ + TDD + QoS
                    |
       PhyTxRequest / PhyRxIndication / PhyTxResult
                    |
       ReferencePhyPort -> Phase 7 OFDM baseband
                    |
         Simulated IQ channel (Phase 9.1)
            Future transport / USRP engine
```

- **ServiceRequest**: immutable application payload, local request
  correlation ID, stream ID, reliable or best-effort policy, local
  submission timestamp. The stream ID is not a radio address.
- **ServiceIndication**: eventual validated, reassembled inbound SDU,
  logical stream and local arrival timestamp.
- **ServiceStatus**: separate acceptance, rejection, confirmed
  delivery or failure. An IQ encode operation cannot confirm delivery.
- **MacLimits**: configurable in-memory admission limits, default
  1 MiB SDU and 1,024-byte PDU. These are development defaults, not
  a negotiated MTU or permanent maximum file size. Oversized SDUs
  must be handled by application flow/fragmentation in later milestones.
- **PhyTxRequest**: opaque PDU bytes, existing PHY frame sequence,
  modulation, native FEC scheme, and sample rate in Hz. Existing
  PHY sequence numbers are not the future MAC packet sequence.
- **PhyRxIndication**: existing CRC-validated decoded PHY header
  and bytes, local observation timestamp, sample index and CFO in Hz.
  PHY CRC is not authentication or MAC/session validation.
- **PhyTxResult**: future transport's local send completion/failure,
  with error reason on failure; not a peer ACK.
- **MacService / PhyPort**: typed interface shapes for integration.
  The stateful MAC endpoint is not yet implemented.

Use exact finite values; timestamps are nonnegative local monotonic
nanoseconds, not wall-clock timestamps or a synchronized remote
clock. Payloads are immutable bytes. Header fields and PHY profile
names respect the existing Phase 7 definitions.

## Working simulation adapter

`ReferencePhyPort` owns resident instances of the validated
`BackendTransmitter` and `BackendReceiver`. It returns flattened
baseband IQ from encode and only complete, within-limit decoded
PDUs from receive. It rejects sample-rate mismatches, oversized
PDUs and invalid IQ/decoder parameters. Noise variance must be
provided by the caller, not secretly derived from simulator SNR.

The adapter uses the existing 64-point FFT and 16-sample cyclic
prefix, with configurable sample rate (default 4 MS/s) and CPU or
CUDA backend (default CPU). Per-PDU modulation and native FEC remain
configurable from the known PHY schemes. Existing arbitrary rate
matching and Phase 8 frozen AI models are untouched; dynamic
AI/profile negotiation is a later milestone. In particular, the
prior 8-byte calibration does not license AI extrapolation to
a larger MAC-encoded packet size.

Neither port initializes a USRP or claims a hardware-ready
protocol. Sequential A-to-B/B-to-A baseband tests do not demonstrate
simultaneous full duplex or actual TDD scheduling.

## Verification

Six new local unit tests assert:

1. Application data contracts, immutable payloads and bounded admission.
2. Invalid application fields and limits are rejected.
3. Invalid PHY requests/received metadata are rejected.
4. Transport completion is not peer delivery.
5. Actual Phase 7 PHY encode/channel/decode in both directions, using
   QPSK/repetition and 16QAM/convolutional over deterministic AWGN
   at 35 dB and exact native FEC header dimensions.
6. Invalid or oversized frames and absent signal do not yield
   accepted RX indications.

The established cumulative test suites remain required in both
asdr-sdr and asdr-ai. No new packages are required.

Next: Phase 9.2 — versioned MAC packet identification and addressing.
