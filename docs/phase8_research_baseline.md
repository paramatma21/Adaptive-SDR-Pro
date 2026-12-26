# Phase 8 research baseline

Phase 7 reference commit: 41e0a1631a639f1fdccd35ec47ead93177a01391.
User reported cumulative software verification PASS. Expected collection: 1345 tests; exact counts, coverage and timing require local evidence.

Maintain separate asdr-sdr (GNU Radio/UHD) and asdr-ai (PyTorch CUDA) environments. Do not upgrade working packages indiscriminately. Both require NumPy, SciPy, reedsolo, pytest and pytest-cov for the current regression. AI additionally requires scikit-learn, torch and xgboost for Phase 8. SDR additionally requires GNU Radio, UHD, numba and pyfftw.

The original configs/*-packages.json files are historical snapshots. AI snapshot lacks reedsolo, subsequently installed locally. Refresh both snapshots from the actual validated environments using conda list --json; do not infer installed versions. These inventories are not portable lockfiles.

Research protocol: retain random seeds, channel configuration, payload sizes, profile IDs and source commit with each dataset. Split by independent channel realizations/seeds before training, validation and test; prevent leakage from repeated frames. Compare conventional ACM with calibrated AI probabilities on identical held-out channels. Report packet success, goodput, latency, calibration and uncertainty, not classification accuracy alone. Keep simulation and hardware results separate. No RF activation in Phase 8.
