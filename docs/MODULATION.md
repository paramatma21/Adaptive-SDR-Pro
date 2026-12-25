# Phase 4 modulation reference implementation

The software provides PSK and rectangular Gray QAM through order 4096, analog AM/FM/PM/SSB, ASK/OOK, binary FSK/GFSK/MSK/GMSK, differential PSK and offset QPSK. RRC shaping and matched filtering, AWGN, independent block Rayleigh/Rician fading, frequency offset and multipath models are available.

Metrics include BER, SER, RMS EVM and ideal spectral efficiency. Offline plots and an AWGN PSK/QAM CSV generator are provided. Axis-sliced QAM and an optional CUDA benchmark are separate from the reference modem.

## Validation

Run python -m pytest in both environments. The integrated waveform tests use known timing, high SNR and long filters for high-order QAM. Known-channel compensation uses oracle channel coefficients and frequency offset, not an implemented estimator.

## Boundaries

No over-the-air verification is claimed. Continuous filter state, blind synchronization, practical equalization, soft decisions, FEC, framing, real-time engine integration and measured adaptive control remain future work. The simulated dataset is not hardware evidence. CPU/GPU deployment selection requires actual benchmark measurements.
