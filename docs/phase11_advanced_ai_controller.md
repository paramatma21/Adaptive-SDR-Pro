# Phase 11 — Advanced AI Controller

## Scope and implementation

Phase 11 adds one receiver-feedback-driven decision point at
`src/adaptive_sdr/intelligence/advanced_controller.py`.

The controller consumes monotonically sequenced receiver channel reports:
measured SNR, BER, packet loss, RTT, jitter, queue depth and throughput.
Invalid, missing, replayed, future or stale reports cannot drive a new adaptive
decision. No simulated observation is presented as real receiver feedback.

## Milestones

1. **Unified controller architecture:** `AdvancedAIController` returns one
   immutable decision containing link, coding, rate, power recommendation and
   multimedia allocation.
2. **Real-time channel-state input:** validated `ChannelState` reports with
   sequence and measurement-time guards.
3. **SNR and BER prediction:** short-window SNR trend plus a transparent
   modulation-dependent BER baseline, blended with actual per-modulation BER
   outcomes after sufficient observations.
4. **Packet-loss prediction:** recency-weighted prediction from receiver reports.
5. **Channel classification:** outage, poor, moderate, good and excellent.
6. **AI modulation selection:** conservative BPSK, QPSK and 16QAM choice.
7. **Transmission-rate selection:** 0.25, 0.5, 0.75 and 1.0 operating factors.
8. **Transmit-power recommendation:** bounded dB recommendation only; this
   software controller does not change USRP gain or transmit power.
9. **Coding/retransmission control:** recommends repetition, half-rate or
   uncoded profile based on observed/predicted link risk. Existing MAC ARQ
   remains responsible for actual retransmission.
10. **Multimedia allocation:** voice-first, then video, then data budget.
11. **Online updates:** delivery and BER statistics update only from explicit
   receiver delivery outcomes; no unlabelled or fabricated training.
12. **Confidence/reliability:** confidence reflects feedback history and SNR
   stability; low confidence selects robust fallback.
13. **Benchmarking:** per-decision median/p95 latency and decision throughput.
14. **Integrated validation:** deterministic software self-check and unit tests.

## Interpretation and limitations

The controller includes an adapter for the existing Phase 9
\`ChannelQualityReport\`; BER and packet-loss counters remain explicit inputs
because that wire report carries SINR/EVM/CFO rather than BER/loss. The first
release is an interpretable adaptive statistical controller, not a
pretrained deep-learning model. Predicted BER is an engineering baseline and
must not be treated as calibrated RF probability. Power is a recommendation,
not a hardware command. Actual retransmission, RF gain changes and live channel
measurements require integration/qualification with the radio runtime after
the software roadmap is complete. This phase's tests are software-only.
