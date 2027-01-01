# Phase 14 — External Primary-User Observation Input

The unified desktop can enable cognitive channel switching only after a live
bidirectional MAC session is running and an external primary-user observation
source is selected.

## Input contract

The selected JSON file must be rewritten by the external detector whenever it
produces a new complete sweep. Use the host's monotonic nanosecond clock so the
desktop can reject stale observations:

```python
import time
observed_ns = time.monotonic_ns()
```

The file schema is:

```json
{
  "version": 1,
  "observed_ns": 1234567890123,
  "observations": [
    {
      "frequency_hz": 2440000000.0,
      "detected": false,
      "confidence": 0.99
    },
    {
      "frequency_hz": 2450000000.0,
      "detected": true,
      "confidence": 0.99
    },
    {
      "frequency_hz": 2460000000.0,
      "detected": false,
      "confidence": 0.99
    }
  ]
}
```

The timestamp above is an example placeholder, not a usable current timestamp.
The observation frequencies must exactly cover the complete scan allow-list
configured in the desktop. Each frequency must appear once.

## Fail-closed rules

- Observations older than one second are rejected.
- A missing or malformed file produces no observations.
- A partial frequency set produces no channel-switch decision.
- Confidence below 0.9 produces no channel-switch decision.
- A frequency marked `detected: true` is treated as occupied by a primary user
  and is protected by the decision policy.
- The scanner's energy detector is not substituted for primary-user detection.
- The receiver feedback provider uses fresh session-bound PHY SNR/SINR and
  peer-reported MAC ARQ ACK/NACK statistics. It does not fabricate BER.
- If either the primary-user feed or receiver feedback is absent/stale, no
  frequency switch is performed.

The decision's power and data-rate values are advisory only. They do not alter
the radio's TX gain or power setting. Retuning is guarded by the live MAC
transport and restores the original RX/TX frequencies if a tune fails.
