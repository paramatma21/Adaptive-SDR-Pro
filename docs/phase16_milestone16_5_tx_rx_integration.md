# Phase 16.5 — Transmitter and Receiver Integration

## Implementation

Extended `RadioConnectionService` with explicit, serialized TX and RX stream
operations over the existing `RadioSession` API.

- TX remains opt-in through the service's `allow_tx=True` constructor option.
- Connecting configures the selected device but starts neither stream.
- `start_tx`, `send`, and `stop_tx` provide bounded IQ transmission through
  the existing session.
- `start_rx`, `receive`, and `stop_rx` provide IQ reception through the
  existing session.
- TX and RX are mutually exclusive, matching the current UHD backend's TDD
  stream constraint.
- Disconnect closes the active session; no automatic RF transmission occurs.

## Tests

Added `tests/test_desktop_radio_streams.py` for explicit TX/RX activation,
IQ send/receive, mutual exclusion, and disconnect cleanup. Tests are authored
and await execution in the developer's local environment.

## Boundary

This milestone integrates IQ stream operations with the desktop radio service.
It does not claim end-to-end MAC/PHY multimedia transmission or RF hardware
validation. GUI controls remain deferred.
