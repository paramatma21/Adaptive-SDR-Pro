# Phase 16.10 — File and Data Transfer

## Implementation

Added `FileDataTransferService` over the existing established MAC `FragmentationEndpoint`:

- Supports generic byte-data and named-file payloads.
- Encodes a bounded transfer envelope with type, UTF-8 base filename, payload length, and SHA-256 digest.
- Uses the existing session-scoped MAC fragmentation and reassembly layer; packet creation is returned as a batch for the existing MAC/PHY scheduler to submit.
- Reassembles out-of-order fragments through the existing endpoint and verifies SHA-256 before exposing a completed transfer.
- Rejects empty payloads, invalid policies, malformed envelopes, unsafe path-bearing filenames, and closed-service operations.
- Exposes outgoing/incoming transfer and byte counters plus rejection diagnostics.

## Integration boundary

This is the application transfer service, not a GUI and not a disk-writing file manager. The caller chooses the destination and performs file saving after receiving a verified `CompletedTransfer`. The returned MAC packets still require normal MAC/PHY admission, scheduling, and transport. Local packet creation is not peer delivery confirmation.

## Tests

Focused tests cover fragmented file round-trip, generic data transfer, single-packet transfer, unsafe filenames, invalid payload/policy, counters, and lifecycle.

**Status:** implementation and focused tests committed; local test execution is pending.
