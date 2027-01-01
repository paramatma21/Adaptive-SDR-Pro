# Phase 16.14 — Connection and Session Management

## Implementation

Added `DesktopSessionService` as the desktop orchestration boundary for one
radio connection and its communication session.

- Exposes explicit `DISCONNECTED`, `CONNECTING`, `CONNECTED`, `STOPPING`,
  and `FAILED` states through immutable snapshots.
- Creates a unique session ID only after the radio service confirms a successful
  connection and records the selected device serial.
- Delegates radio open/configuration and TX/RX operations to the existing
  `RadioConnectionService`; TX and RX remain explicit and mutually exclusive.
- Supports registration of session-owned resources and closes them in reverse
  registration order during disconnect.
- Attempts all cleanup operations, including radio disconnect, if one resource
  fails to close; reports a failed shutdown rather than claiming disconnection
  succeeded cleanly.
- Supports idempotent disconnect and reconnect after a clean disconnect.

The service does not start media automatically, claim that a remote peer is
connected, or change the Tkinter interface. Media services are registered by
the caller only after they have been created for the active session.

## Files

- `src/adaptive_sdr/desktop/services/sessions.py`
- `tests/test_desktop_sessions.py`

## Validation

Run on the development laptop:

```powershell
python -m pytest -v tests/test_desktop_sessions.py
```

**Status:** PASS — developer reported **11 tests passed** for `tests/test_desktop_sessions.py`.
