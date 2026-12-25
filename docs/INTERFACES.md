# Module interface contracts

These are architectural contracts, not implemented wire protocols.

| Boundary | Input | Output |
|---|---|---|
| Hardware / PHY | Timestamped complex IQ, sample rate in Hz, channel index | IQ buffers and stream status |
| PHY / MAC | Bits, modulation and coding settings | Decoded bits, synchronization and quality metrics |
| MAC / applications | Byte payload, stream identifier, delivery policy | Validated payload and delivery status |
| Intelligence / controller | Timestamped SNR, EVM, PER, goodput, queue and device telemetry | Proposed modulation, coding and scheduling settings |
| Controller / hardware | Validated link configuration | Applied configuration and error status |

Use explicit units, bounded queues, monotonic timestamps for durations, versioned messages, cancellation and explicit error reporting. The controller validates all AI proposals against device capabilities, authorized spectrum and link constraints. No AI component directly enables RF transmission. Exact binary framing remains pending design and interoperability tests.
