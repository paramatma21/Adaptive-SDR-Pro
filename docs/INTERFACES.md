# Module interface contracts

This document describes the main architectural boundaries. It is not a complete inventory of every implemented class, message, or wire field. For implementation details, use the current source under `src/` and the phase-specific documentation linked below.

| Boundary | Input | Output |
|---|---|---|
| Hardware / PHY | Timestamped complex IQ, sample rate in Hz, channel index | IQ buffers and stream status |
| PHY / MAC | Bits, modulation and coding settings | Decoded bits, synchronization and quality metrics |
| MAC / applications | Byte payload, stream identifier, delivery policy | Validated payload and delivery status |
| Intelligence / controller | Timestamped link and device telemetry | Bounded proposed modulation, coding and scheduling settings |
| Controller / hardware | Validated link configuration | Applied configuration and error status |

## Implementation status clarification

The statement in earlier revisions that exact binary framing was pending described the pre-Phase-9 interface-design baseline. It is no longer a current project-wide status statement. Phase 9 subsequently implemented the bidirectional MAC packet and reliability path, including packet identification/addressing, sequencing, fragmentation/reassembly, ACK/NACK and selective-repeat recovery, feedback, flow control, and QoS. See [Phase 9 MAC architecture](phase9_mac_architecture.md) and [Phase 9 final validation](phase9_final_validation.md).

Phase 10 builds the multimedia software path on those MAC services. Its software completion and its limits are documented in [Phase 10 multimedia architecture](phase10_multimedia_architecture.md) and [the project roadmap](../ROADMAP.md).

## Engineering constraints

Use explicit units, bounded queues, monotonic timestamps for durations, versioned messages, cancellation, and explicit error reporting. Controller proposals must be validated against device capabilities, authorized spectrum, and link constraints. AI components must not directly enable RF transmission.

Software interface and simulation validation do not establish interoperability over the air. Hardware-dependent behavior remains subject to the later two-USRP B210 validation stage described in the roadmap.