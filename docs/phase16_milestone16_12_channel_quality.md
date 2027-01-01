# Phase 16.12 — Real-Time Channel-Quality Dashboard

## Implementation

Added `ChannelQualityDashboardService` as a desktop telemetry adapter over the
existing MAC `ChannelFeedbackSnapshot`. It accepts only fresh, accepted
receiver reports and ignores duplicate session/sequence pairs. It maintains a
bounded recent-measurement window and publishes immutable snapshots.

Displayed measurements are receiver-measured SINR, optional SNR, training EVM
(in dB and RMS), and carrier-frequency offset (CFO). Snapshot data includes
mean/minimum SINR, mean available SNR, mean training EVM, mean CFO, report age,
freshness, accepted-report count, and stale-report rejection count.

The service does not invent BER, packet-error rate, throughput, RSSI, or other
metrics absent from the quality-feedback report. It does not acquire IQ, send
feedback, control the radio, or modify the GUI. The existing MAC feedback
runtime remains responsible for measurement and freshness/session validation;
this adapter provides bounded dashboard aggregation only.

## Files

- `src/adaptive_sdr/desktop/services/channel_quality.py`
- `tests/test_desktop_channel_quality.py`

## Validation

Focused test command:

```powershell
python -m pytest -v tests/test_desktop_channel_quality.py
```

**Status:** implementation committed; developer test run pending. This is
software integration evidence only, not RF qualification.
