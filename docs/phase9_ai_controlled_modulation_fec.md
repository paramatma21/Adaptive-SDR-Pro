# Phase 9.14 — AI-controlled modulation and FEC switching

A portable packet-success decision-tree model plus MAC/TDD transmit adapter
select native-rate modulation/FEC independently for each eligible DATA PDU.
It does not change the existing Phase 8 model schemas, Phase 9 feedback wire
format, ARQ identity, TDD schedule, radio configuration or application payload.
The implementation is software only; no hardware clock alignment or OTA
throughput, reliability, range, or latency has been established.

## Dedicated compact-feedback model

Phase 9.13 conveys different measurements from Phase 8's repeated sounding
probe. Do not zero-pad these fields into an ANN/CNN/RF/XGBoost model trained on
that full feature schema. This stage instead trains a compact decision-tree
classifier on the same Phase 9.13 estimator: effective training SINR in dB,
flat-fit training EVM in dB and absolute receiver CFO in Hz. Optional SNR is
not required or used in this model (no noise-only calibration in training).
One small tree is trained per candidate profile and PDU size bucket. Runtime
prediction uses serialized counts and numeric thresholds, not sklearn; the
existing scikit-learn environment is needed only for retraining.

Default reference candidate set:

| Modulation | Native FEC |
| --- | --- |
| BPSK | Repetition (1/3) |
| QPSK | Repetition (1/3), none (1) |
| 16QAM | Repetition (1/3), none (1) |
| 64QAM | None (1) |
| 256QAM | None (1) |

This is a deliberately bounded model, not a restriction on the modulation or
FEC modules already implemented. No untrained profile is selected by the
model. More modulation/FEC choices or sample rates require matched data and
model variants. The model supports 4 MS/s; PDU-size buckets are 128, 512 and
1024 bytes including MAC overhead. Intermediate DATA lengths use the next
larger trained bucket as an approximate, generally conservative proxy; exact
on-air duration uses the actual length. Unsupported sizes/rates or measurements
outside the observed per-feature training domain get robust fallback.

## Training evidence and limits

`configs/phase9_compact_acm_model.json` is the versioned simulation model and
training report. The trainer sends a prior robust reference DATA PDU through
the existing OFDM modulator, channel and CRC-valid receiver. Only a decoded
probe supplies the compact measurement, extracted from actual received
training IQ and decoder timing/CFO. Then independently impaired candidate
DATA packets use the same simulated nominal AWGN/CFO condition. A candidate's
label is exact decoded MAC packet equality, not a theoretical SNR threshold.
The synthetic nominal SNR and channel parameters are not inference features.
The noise variance supplied to the reference decoder is fixed, not a model
input. Training and held-out outcomes are disjoint by channel group, and no
held-out group is used to fit any tree. The dataset uses eight nominal SNR
levels (6–36 dB), five seeded independent repeats per level, last repeat as
held-out, and the fixed 4 MS/s reference PHY. Missing probe groups are reported
and omitted rather than imputed. The artifact records group counts, candidate
trials, held-out success and profile counts, source/trace hashes and package
versions. Reference training is reproducible with the same software and seed:

```powershell
python -m adaptive_sdr.intelligence.compact_acm --output results/runs/phase9_compact_acm_retrained.json --seed 914
```

Choose a new output path; the trainer refuses to replace a model. The committed
small simulation training run is not a hardware calibration or statistically
strong guarantee. Leaf success is an empirical training fraction, not a
calibrated probability or a confidence bound. Test results are conditional on
a decoded probe and steady nominal conditions, not a measure of an entire
fading/outage distribution. Multipath, rapidly changing channels, substantial
interference, and other real RF conditions remain unvalidated for this model.

## MAC policy and TDD integration

Create one `AdaptiveProfileTransmitter` with an established `ChannelFeedbackEndpoint`,
matching `TddScheduledPort`, loaded `CompactModel`, and optional configuration.
`prepare(packet, phy_sequence, now_ns, retry=False)` returns the actual scheduled
burst plus the decision and diagnostic information. It does not send IQ.

- All control (including ACK, bitmap ACK, heartbeat and quality report) uses
  BPSK/repetition, independent of the model. Handshake still uses the existing
  port before this session-bound adapter can be created.
- DATA uses the latest validated, fresh peer report. Candidate leaf training
  success must be at least 0.90 with at least three independent training
  groups by default. Rank qualified profiles by predicted success times exact
  MAC PDU bits per actual OFDM airtime. This is not net application goodput;
  TDD guards, control overhead, processing and retransmission are additional.
- A 5% configurable minimum predicted gain avoids small switches while the
  previous DATA profile is still eligible. An ineligible previous choice is
  not retained. The implementation uses native coding rates and the existing
  fixed bootstrap header, so the receiving PHY can decode each frame's profile
  without out-of-band modulation synchronization or a new MAC envelope.
- Check exact native frame sample count (header, CRC, FEC blocks, modulation,
  training and cyclic prefix) and forecast the existing serialized TDD slot.
  Reject model candidates if the frame cannot fit or report would be expired
  by actual reserved completion; verify forecast against the actual IQ burst
  and reservation. No speculative reservations or scheduler preemption.
- Missing, stale, out-of-domain or unsupported feedback selects robust
  BPSK/repetition with no predicted success claim. Explicit retry uses the
  same robust profile without altering the immutable MAC packet, ARQ sequence
  or packet ID. Robust fallback is not guaranteed to decode. If it cannot fit
  the TDD slot, fail explicitly; caller should fragment or configure the slot.
- The sender can log reason, selected modulation/coding, report sequence and
  age at reserved completion, empirical score/support, actual IQ samples,
  predicted rate and profile switches. A prepared waveform never implies
  successful transmission, ACK or delivered application data.

Training is CPU-based; compact tree traversal does not require GPU or new
runtime dependencies, while the existing PHY port retains its configured
backend. No hardware access is performed during Phase 9.

## Tests

`python -m pytest -q -rs tests/test_mac_adaptive_profile.py` checks model schema,
actual OFDM sample-count formula, low/high quality selection, fallback,
retry/control and session isolation, size/rate support, feedback expiry across
TDD wait and slot capacity. Actual TDD simulation uses decoded DATA to create
quality feedback, transports it in the reverse slot, switches modulation and
FEC, and decodes the subsequent CRC-valid DATA through the existing PHY.
A separate test preserves reliable MAC payload recovery and bitmap ACK
completion. All prior modules remain unchanged.
