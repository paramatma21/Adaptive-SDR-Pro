# Phase 16.6 — Modulation Configuration

## Implementation

Added `ModulationConfigService` as the non-visual modulation configuration
model for the desktop application.

- Supports explicit BPSK, QPSK and 16QAM preferences.
- Supports manual and feedback-adaptive selection modes.
- Rejects unsupported modulation names and selection modes.
- AI decisions are rejected in manual mode.
- Adaptive AI decisions require an explicitly accepted receiver-feedback
  indication before the modulation state can change.
- The service is thread-safe and exposes immutable configuration snapshots.
- This milestone does not add UI controls or independently invoke the AI
  controller; those integrations are separate milestones.

## Tests

Added `tests/test_desktop_modulation.py` for defaults, supported values,
invalid values, manual-mode protection, and feedback-gated AI selection.
Tests await execution in the developer's local environment.
