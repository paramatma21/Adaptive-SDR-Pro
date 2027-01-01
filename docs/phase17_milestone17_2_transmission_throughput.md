# Phase 17.2 — Transmission throughput optimization

## Implementation

Optimized the reference OFDM receive synchronization path in
`src/adaptive_sdr/phy/automatic_sync.py`.

The previous detector swept 17 coarse carrier-frequency-offset (CFO)
hypotheses. Each hypothesis corrected the complete IQ buffer and ran a full
matched-filter frame search. The optimized path instead uses the repeated
half-symbol in the OFDM training preamble to calculate a normalized sliding
correlation and CFO estimate in one vectorized pass. It then applies the
existing matched-correlation verification only to candidate training frames.

The change preserves the existing OFDM training format, frame detector
threshold, CFO correction convention, and returned Synchronization structure.
It does not alter packet formats, modulation, FEC, MAC scheduling, or RF
settings.

## Regression coverage

Existing automatic synchronization tests cover sample offsets, CFO values,
noise, and correction. Additional tests cover multiple frames with different
CFO values and CFO values near the repeated-half ambiguity limit.

## Validation

Implementation is committed to `develop`. Local focused tests and the
end-to-end profiling benchmark are pending. Do not report a throughput gain
until the tests pass and before/after benchmark results are recorded.

Run on Laptop 1:

```powershell
git pull origin develop
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_automatic_sync.py tests/test_frame_detection.py tests/test_end_to_end_profiling.py
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python scripts/profile_end_to_end.py
```

The profiling benchmark remains software-only simulated MAC/OFDM/TDD transport
and separate in-memory native codec checks. It does not establish USRP RF
throughput or hardware performance.


### Synchronization timing refinement

Initial validation exposed a timing error: the repeated-half correlation peak may sit on a short plateau, so its midpoint is not guaranteed to equal the OFDM frame boundary. The detector now searches a bounded local timing window around each coarse peak, estimates CFO from the exact repeated training halves at each candidate boundary, and selects the strongest verified full-training correlation. This keeps the one-pass coarse search while restoring exact frame-boundary verification. Validation remains pending until the focused tests and end-to-end benchmark pass.
