# Extension modules

## Status
| Feature | State |
|---|---|
| FEC, soft Viterbi, interleaver, scrambler | in TX/RX path (FEC option), simulation-tested |
| OFDM | in TX/RX path (Waveform = ofdm), simulation-tested |
| Tracked + equalised single carrier | in TX/RX path when sc + FEC; sc without FEC is the original modem |
| AES-256-GCM file encryption, signed headers and feedback, replay check | in TX/RX path (key file), simulation-tested |
| RF dataset logging | both sides, opt-in; no real RF data yet |
| SIMO/MISO/MIMO | baseband math only; no two-channel UHD code |
| Jitter buffer / live streaming | unit-tested helper only; not on the radio |

Feedback always uses the original single-carrier BPSK frame.
OFDM fills the sampled band, so it needs about 6 dB more signal power than single carrier for the same Es/N0.
Automated simulated trials: python -m ext.trials 5 25

Dependencies: cryptography (encryption), scikit-learn (training only).

## Hardware verification (nothing below has been run)
1. Cable test first: TX to RX through attenuators (at least 30 dB, check B210 input limits). Never connect directly.
2. 10 transfers each of BPSK, QPSK, 16-QAM with the same file. Note time, rounds, missing packets, SHA-256.
3. Count any O (overflow) or U (underflow) characters in the console.
4. Repeat with ASDR_TIMING=legacy on both laptops and compare.
5. Over the air, permitted frequency and power only: 1, 3, 10 m, then farther. Keep antenna, gain and height fixed.
6. AI data: set ASDR_DATASET, use AI mode, vary distance and gain across many separate runs.
7. Train: python -m ext.rfdata rf.jsonl candidate.json . Replace the shipped model only if the candidate has
   no more false-optimistic decisions on held-out runs and passes a fresh hardware test.

Distance log columns: date, distance_m, frequency, tx_gain, rx_gain, mod, snr_db, ber, per,
throughput_bps, rounds, sha_ok.
