# Phase 16.4 — Device Connection and Configuration Service

## Implementation

Added `adaptive_sdr.desktop.services.radio.RadioConnectionService` as the owner of one desktop-managed `RadioSession`.

- Binds a selected `DiscoveredDevice` serial to an existing `RadioConfig`.
- Rejects a configuration whose explicit serial conflicts with the selected device.
- Reuses the existing `UHDBackend` and `RadioSession`; no duplicate UHD implementation was introduced.
- Opens and applies the radio configuration through `RadioSession.open()`.
- Keeps TX disabled by default through `UHDBackend(allow_tx=False)` unless the service is explicitly constructed with TX enabled for milestone 16.5.
- Does not start RX or TX streams during connection.
- Exposes an immutable connection snapshot and idempotent disconnect/close operations.
- Does not claim a connection until the backend successfully opens.

## Tests added

`tests/test_desktop_radio.py` covers selected-device binding, serial mismatch rejection, duplicate-session rejection, idempotent close, and failed-open state handling.

The developer ran the Phase 16.1–16.4 focused suite: **16 passed in 2.10s**. No hardware validation is claimed.

## Scope boundary

This milestone provides the software connection/configuration service. It does not add GUI controls, start communication streams, or integrate transmitter/receiver pipelines; those remain later milestones and GUI work is deferred until after Phase 17.
