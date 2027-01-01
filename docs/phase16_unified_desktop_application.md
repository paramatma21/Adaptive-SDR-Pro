# Phase 16 — Unified Desktop Application

## Purpose

Deliver one desktop application for bidirectional SDR multimedia communication. The application will bring radio configuration, transmit/receive control, AI-driven adaptation, live media, file transfer, spectrum visibility, link-quality telemetry, packet statistics, and session management into one coordinated user experience.

This document defines milestone **16.1 — Unified desktop application architecture**. It is an architecture baseline, not a claim that the complete application or its hardware workflows are already implemented.

## Architecture principles

1. **One application shell:** one process and one top-level window own the application lifecycle and navigation.
2. **Reuse existing domain services:** the desktop layer composes existing hardware, MAC, AI, multimedia, networking, and spectrum modules; it must not duplicate PHY/MAC algorithms.
3. **Explicit ownership:** one session coordinator owns radio and communication-session lifecycles. Every acquired resource has a defined close path.
4. **Responsive interface:** UHD calls, stream reads/writes, codec work, discovery, and file I/O must not execute on the UI thread.
5. **Message-based UI updates:** background workers publish immutable status/telemetry events through a bounded thread-safe event channel. Only the UI thread updates widgets.
6. **Safe activation:** device discovery and configuration are non-transmitting operations. TX/RX starts only after an explicit user action and validated configuration.
7. **Feedback-gated adaptation:** the AI controller may change the operating point only from fresh, accepted receiver feedback. Missing, stale, or low-confidence feedback must remain visible and must not be presented as a successful AI decision.
8. **Observable failures:** errors are surfaced with the affected subsystem and session state; a failed service must not silently appear connected or healthy.
9. **Incremental integration:** each later milestone adds a capability behind a service boundary and focused tests before the integrated application is validated.

## Logical component architecture

```text
Desktop Application (single process / single window)
|
+-- Presentation
|   +-- Application shell and navigation
|   +-- Device and radio configuration view
|   +-- TX/RX and session controls
|   +-- Audio, video, and file-transfer views
|   +-- Spectrum, channel-quality, and packet dashboards
|   +-- Event log and error presentation
|
+-- Application orchestration
|   +-- Application lifecycle coordinator
|   +-- Device discovery/configuration service
|   +-- Communication session coordinator
|   +-- Capability-specific service facades
|   +-- Telemetry/event dispatcher
|
+-- Existing domain services (reused, not reimplemented)
    +-- Hardware: RadioConfig, RadioSession, UHDBackend
    +-- MAC/TDD: connection, feedback, scheduling, packet services
    +-- AI: AdvancedAIController and feedback-gated runtime adapters
    +-- Multimedia: audio/video capture, codecs, media TX/RX and playout
    +-- Spectrum: sensing, occupancy, interference and dashboard telemetry
    +-- Networking/security: discovery, peer/session and secure transport
```

The diagram shows logical ownership and dependency direction, not a claim that all connections are implemented.

## Package boundaries

The desktop integration layer is planned under `src/adaptive_sdr/desktop/`:

- `application.py`: top-level application lifecycle and dependency composition.
- `events.py`: immutable application events and bounded event delivery contracts.
- `state.py`: read-only application/session snapshots for presentation.
- `services/devices.py`: device discovery and validated radio configuration.
- `services/sessions.py`: coordinated communication-session start, stop, and close.
- `services/telemetry.py`: aggregation of radio, AI, MAC, media, and spectrum metrics.
- `workers/`: cancellable background workers for blocking or continuous operations.
- `ui/`: window shell, navigation, views, and UI-thread event polling.

The package should be introduced incrementally with the relevant milestone. This architecture document does not require creating empty placeholder modules.

## Threading and event flow

- The UI thread owns all widgets and presentation state.
- Each long-running radio or media operation is owned by a cancellable worker/service, not by a widget callback.
- Workers publish typed events to a bounded queue. Queue overflow policy must preserve current state and critical errors rather than allowing unbounded memory growth.
- The UI polls/drains events on its own event loop and renders snapshots.
- Start/stop/close operations are explicit commands routed through the session coordinator.
- Shutdown order: reject new commands, request worker cancellation, stop media and MAC activity, stop radio streams, close radio sessions, release media/device resources, then destroy the window. Shutdown must be idempotent and report timeout/failure.

## Session lifecycle

The application lifecycle and communication-session lifecycle are separate state machines.

Application states: `STARTING`, `READY`, `SHUTTING_DOWN`, `CLOSED`, `FAILED`.

Communication session states: `DISCONNECTED`, `DISCOVERING`, `CONFIGURED`, `CONNECTING`, `CONNECTED`, `STOPPING`, `FAILED`.

A device being discovered is not a connected session. A configured session is not an active stream. A connected status must be based on successful service/session state, not merely a button click.

## Existing integration points

- Hardware discovery and radio access: `adaptive_sdr.hardware.uhd_backend.discover`, `UHDBackend`, `RadioConfig`, and `RadioSession`.
- AI feedback integration: `AdvancedAIMacRuntime` and the existing advanced controller runtime; only accepted, fresh receiver reports may drive adaptive decisions.
- Multimedia integration: `AdaptiveMediaTransmitRuntime` and existing media capture/encoding/transmit/receive/playout components.
- Spectrum monitoring: `analyze_iq_window`, spectrum sensing, and `SpectrumMonitor` telemetry.
- Existing standalone spectrum monitor is a reference implementation for device discovery and background IQ acquisition; it is not the final unified application shell.

The desktop layer must use adapters around these existing APIs where their lifecycle or threading contracts require it. It must not call private implementation details as a substitute for a supported service contract.

## UI technology baseline

The current repository's desktop GUI is implemented with Python's standard-library Tkinter. Reusing Tkinter for the unified shell avoids adding a new mandatory GUI dependency and allows the existing spectrum monitor functionality to be integrated. The UI must remain modular so presentation views can be evolved without changing radio, MAC, AI, or multimedia services.

## Milestone boundaries

| Milestone | Responsibility |
| --- | --- |
| 16.1 | Define the application architecture and ownership boundaries (this document). |
| 16.2 | Implement the unified application shell and interface design. |
| 16.3–16.4 | Implement device discovery, connection, and configuration views/services. |
| 16.5–16.7 | Integrate TX/RX, modulation controls, and feedback-gated AI controller. |
| 16.8–16.10 | Integrate live audio, live video, and file/data transfer interfaces. |
| 16.11–16.13 | Integrate spectrum, channel-quality, and packet/error dashboards. |
| 16.14–16.15 | Complete session management, logging, and error handling. |
| 16.16 | Run complete integrated software validation and record results. |

## Validation criteria for 16.1

- The application shell, orchestration, service, worker, and domain boundaries are defined.
- Radio and multimedia resource ownership and shutdown responsibilities are explicit.
- The UI-thread rule and bounded event-delivery model are documented.
- Session state semantics distinguish discovery, configuration, connection, and active communication.
- AI decisions are explicitly gated by fresh accepted receiver feedback.
- The document maps each of the 16 Phase 16 milestones to a defined architectural responsibility.

**Architecture status:** specification completed.

## As-built implementation status — 2027-01-01

The subsequent Phase 16 implementation now provides the unified Tkinter
application and the live composition path described by this architecture.
The default launcher discovers compatible UHD devices without opening them.
After the user connects a selected device and establishes the authenticated
peer session, the desktop constructs the UHD hardware-time TDD MAC runtime
and attaches feedback-gated compact ACM, reliable file transfer, optional
PTT/Opus voice, optional H.264 prerecorded-video transport/playback, spectrum
monitoring, receiver-quality telemetry, packet statistics, session lifecycle
and logging.

The implementation uses dynamically selected UHD device serials; no serial
is fixed in source. The secure peer handshake provisions directional session
keys and secure MAC packet encoding. The cognitive-radio workflow requires
fresh complete primary-user observations and actual peer ACK/NACK plus
receiver SNR/SINR. Missing or stale inputs block switching. Active MAC traffic
is paused around spectrum scans and retunes, with frequency rollback on
failure.

The live software composition is covered by fake-backend and software
integration tests. Optional native media dependencies are installed through
the `media` extra; the H.264 path also needs a working FFmpeg/PyAV runtime and
the voice path needs native Opus support. These software tests do not prove
physical RF timing, external 10 MHz/PPS synchronization, on-air encrypted
delivery, or live media quality. Those remain hardware validation tasks.
