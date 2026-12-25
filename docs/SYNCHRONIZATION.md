# Phase 5: synchronization and equalization

Reference modules cover preamble and energy detection, coarse/fine CFO, carrier phase loops, timing recovery, clock resampling, digital AGC, LS/LMMSE channel estimation, ZF/MMSE, LMS/NLMS/RLS, DFE/CMA, pilot quality monitoring, streaming preamble detection and phase-continuous frequency correction.

The receiver integrates known-format symbol-rate frame detection, supplied CFO correction, flat LS estimation, linear equalization and constellation decisions. Final regression tests exercise noisy flat channels, positive and negative supplied CFO, and PSK/QAM through 4096-QAM. These are simulation tests, not RF results.

## Remaining engineering work
- Automatic acquisition and tracking of timing, CFO and sample-clock errors in the integrated receiver.
- Pulse-shaped continuous receiver, adaptive equalizer integration and realistic multipath validation.
- Persistent UHD integration, RF calibration, hardware testing and measured end-to-end throughput.
- CPU/CUDA backend selection based on recorded benchmark measurements; no speedup is assumed.
- Pilot effective SNR includes residual distortion. CMA is principally intended for constant-modulus signals.
- Dense FIR equalization is a bounded reference implementation, not a production streaming solver.

Run the full pytest suite in both asdr-sdr and asdr-ai. CUDA tests may skip where CUDA is unavailable. No RF transmission is required or authorized by these tests.
