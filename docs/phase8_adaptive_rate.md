# Phase 8.18 — Intelligent modulation, FEC and rate selection

This milestone connects the frozen, validation-selected Phase 8.16 ACM
controller and Phase 8.17 inference engine to the existing Phase 7 OFDM
transceiver. It adds no new dependencies and does not send RF.

## Operational contract

1. Construct a resident `IntelligentRateController` with the portable
   ACM comparison bundle. The validation winner is used; a null winner
   means no transmission, not an implicit replacement model.
2. Independently sound the channel, extract receiver-observable features
   with `ChannelFeedback.from_iq`, and update feedback with increasing
   sequence numbers and nondecreasing timestamps (same monotonic clock
   as the eventual sender). Feedback is immutable. Reject duplicates
   and out-of-order updates. This is a single-owner controller, not a
   multithreaded feedback transport.
3. Call `encode(payload, sample_rate, now, sequence)` for each frame.
   Missing, future, stale, undetected or sample-rate-mismatched feedback,
   unsupported payload/sample-rate contexts and unsupported quality
   regions cause explicit abstention. The configurable default freshness
   window is 0.5 s; it is a development setting, not an experimentally
   established radio deadline. A caller must obtain new observations and
   must not queue a selected waveform indefinitely.
4. The frozen policy chooses a calibrated modulation and native FEC
   profile. The net offered bitrate is exact payload bits divided by
   full coded OFDM frame airtime; selected code rate is k/n. Expected
   goodput is offered bitrate times predicted packet success. The
   RL policy retains its learned Q ranking and all policies retain their
   existing reliability and support gates. This is NOT free adjustment of
   radio sample rate or arbitrary FEC rates. No untrained profile,
   payload length or sample rate is extrapolated.
5. Encode with the existing backend and verify native FEC dimensions
   and waveform length against the calibration profile. Return the
   plan and IQ waveform, or an explicit reason and no waveform.

## Held-out simulation

The CLI verifies the input dataset digest, comparison bundle/report
digest and inference report/benchmark digest and selection identity.
The preceding parity evidence must cover the selected model. Auto
uses CUDA for an eligible ANN only when Phase 8.17 verified CUDA
parity; all classical models run on CPU. PHY backend is independent.
No fit, calibration, thresholds, policy selection or other training
is changed using held-out observations.

Exactly one fresh probe per held-out realization. The sender sees
only measured channel features. Encode the selected profile, pass
the IQ through the simulated channel, and decode with receiver-probe
variance: the larger of estimated noise and residual impairment
power (with a positive numerical floor). Unit-normalized OFDM FFT
preserves white noise variance; a scalar residual is only an
approximation for nonwhite interference. The reference recorded
outcome used the earlier simulator-oracle noise convention; it is
reported separately, never used to select a profile or decode the
new packet. Successful delivery requires exact payload and frame
identity after decoding. Per-request selected-profile parity with
the original controller and aggregate recorded-outcome parity with
Phase 8.16 are checked. Measured-decoder outcomes may differ;
this is reported, not artificially repaired.

Independent groups use the original frame sequence zero to match
the calibration, increasing feedback sequences, and a **logical**
5 ms feedback delay. The freshness window must admit that delay.
Host feature, selection and packet-processing times are independently
measured in milliseconds. There is no real-time scheduling guarantee.
Profile changes are between attempted independent replay cases, not
an actual time-varying link. No retransmission, feedback-wire
latency, duplexing, application headers or sound/video codecs yet.

```powershell
python -m adaptive_sdr.intelligence.adaptive_rate --input datasets/raw/acm_reference_<stamp>.csv --comparison results/runs/model_comparison_<stamp> --inference results/runs/inference_<stamp> --output results/runs/adaptive_rate_<stamp> --device auto --phy-backend cpu
```

The output directory contains **decisions.csv** and **report.json**.
It reports packet delivery, outages, PER, profile counts, predicted
and realized rates, processing times, and both data-only and
probe-inclusive airtime goodput. Neither airtime rate represents
end-to-end wall-clock speed. Report and CSV remain local generated
research outputs.

## Local CPU validation

Six new tests cover fresh/stale/replayed/mismatched feedback, frozen
learned-policy selection, invalid inputs, real frame encode/decode,
outage semantics, test-only replay, and hash/provenance rejection.

A separate 1,024-row smoke experiment used 64 independent groups,
four modulations (BPSK, QPSK, 16QAM, 64QAM), four FEC profiles
(none, repetition, Hamming, convolutional), AWGN and multipath,
8-byte payloads and 4 MS/s. A train-only threshold controller
was used for the CPU smoke, **not** presented as the user's
Phase 8.16 winner. In eight test groups, six were attempted and
all decoded exactly; two probes were unavailable. Actual selected
profiles were QPSK/none (4) and QPSK/convolutional (2).
Recorded outcomes and receiver-observable decoding agreed in all
six attempts. Data-only calculated goodput was 240 kb/s and
probe-inclusive 157.9 kb/s. These tiny smoke-run figures are
not field performance. The user's prior comparison/inference
artifacts and broader Windows/CUDA tests must still be run.
