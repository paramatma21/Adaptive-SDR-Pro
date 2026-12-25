# Integrated baseline validation — 2026-12-25

Source: user-provided ASDR_integrated_folders.zip, extracted in a Linux test environment. This archive is not yet imported into this repository.

| Suite | Passed | Skipped | Failed |
|---|---:|---:|---:|
| Laptop1 test_integration.py | 4 | 0 | 0 |
| Laptop2 test_integration.py | 4 | 0 | 0 |
| Laptop1 test_ext.py | 7 | 0 | 0 |
| Laptop2 test_ext.py | 6 | 1 | 0 |
| Laptop1 test_rectification.py | 7 | 0 | 0 |
| Total | 28 | 1 | 0 |

Laptop2 training test skipped because the model is on Laptop1. Tests cover simulated file recovery, authenticated feedback, replay rejection, wrong keys, FEC, OFDM, equalization, MIMO math, jitter buffering, dataset training, sample rates, CFO and clock offset, duplicate/stale feedback and repeated file sessions. Simulated AI selected BPSK at 8 and 14 dB, 16QAM at 30 dB.

No physical radio, GUI, full multimedia regression or 64-QAM hardware test was performed in this run. These results apply to the supplied archive, not the partial legacy snapshot currently in GitHub. Next: import the complete archive, verify integrity, then establish repeatable CI and hardware validation.
