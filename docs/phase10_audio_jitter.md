# Phase 10.7 — Adaptive audio jitter buffering and Opus PLC

The AudioJitterBuffer accepts validated ReceivedVoice objects from the
Phase 10.6 VoiceReceiver and produces scheduled local PCM16 PlayoutFrame
objects. The supplied persistent OpusDecoder is used exclusively by this
buffer, not by the immediate-decoding helper at the same time. All calls
are serialized with the receiver and PTT controller. No real audio
device, microphone, radio, or network connection is opened by this code.

## Defaults

| Setting | Default | At 20 ms per frame |
| --- | --- | --- |
| Minimum target | 1 frame | 20 ms |
| Initial target | 2 frames | 40 ms |
| Maximum target | 4 frames | 80 ms |
| Buffer capacity | 16 frames | Bounded sequence window, not a 320 ms delay target |
| Consecutive missing slots | Up to 3 | Up to 60 ms of PLC/silence before rebuffering |
| Stable frames to decay loss penalty | 20 | 400 ms of decoded audio |

These are configurable, not measured RF end-to-end latency. The effective
maximum delay is capped by the receiver's existing local receive-age
limit divided by the configured audio frame duration. Longer frame
formats may therefore start with fewer frames. A receiver age limit
below the configured minimum is rejected instead of silently exceeding
it. A delay increase is also limited when it would expire an already
schedulable buffered packet.

## Reordering and adaptation

The first packet anchors local playout to its receiver arrival plus
target prebuffer delay (or current time if it already waited). Earlier
sequence positions may arrive during prebuffer and be inserted within a
bounded sequence horizon, without restarting the local deadline.
Duplicates, already-consumed frames, inconsistent PTS offsets and
out-of-window packets are rejected. Arrival metadata is from Phase 10.6;
sender capture times never participate in receiver age calculations.

A bounded interval EWMA estimates interarrival jitter from the absolute
difference between successive forward packet arrival intervals and
sender presentation intervals. Reordered arrivals do not corrupt the
estimator. Target delay uses the minimum plus rounded-up 4 × estimated
jitter, constrained to the effective min/max, with startup warmup and
a loss penalty. This is a deterministic adaptive algorithm, not a new
trained AI model. The estimate is retained across talk spurts of the same
connection; the interval baseline is reset when the token changes.

The target can grow before first playout. During an active talk spurt,
one-frame bounded deferral on an underrun gives a late frame another
chance to arrive. It does not emit duplicate media positions or perform
time stretch; a physical sink may insert silence while waiting. Reductions
are applied on rebuffering or the next talk spurt, not by arbitrarily
dropping valid speech to shrink the delay. A slow consumer skips elapsed
playout slots in bounded arithmetic instead of emitting a burst of old
frames. Very large discontinuities can re-anchor when no useful nearby
audio remains. Expired arrivals are removed and never decoded.

## Missing and damaged packets

At a scheduled missing position, once bounded deferral is unavailable,
the native Opus decoder conceals exactly one contiguous frame if it has
valid prior state. With no valid history or on a codec error, a correctly
sized zero PCM frame is returned instead. Synthetic output retains the
logical sequence, PTS and duration, has explicit CONCEALED or SILENCE
classification, and uses capture time zero because an actual source
capture observation is unknown. This is an approximation, not bit-exact
recovery of the original speech.

Both synthesized output and elapsed skipped slots count toward bounded
loss handling. After the configured consecutive missing limit, rebuffer
from an available later packet or idle until fresh speech arrives. No
indefinite PLC run and no voice retransmission are initiated. On codec
discontinuity/invalid data, reset decoder history before the next real
decode.

## Application integration

- Pass accepted VoiceReceiver units to push(unit, receiver_now_ns).
- Poll using the receiver's monotonic clock and the snapshot's next_due_ns.
  Poll returns at most one PCM PlayoutFrame, or None; it does not sleep,
  start a playback device, or emit catch-up bursts.
- Recheck eligible(playout_frame, receiver_now_ns) before handing each
  scheduled frame once to a local sink. It must still have the current
  receive token and be inside its local output time window.
- A released/revoked/expired talk spurt immediately flushes buffered
  speech on the next serialized push, poll, snapshot or eligibility
  check. Codec histories reset between talk spurts. The application must
  also flush any subsequent playback-device queue when permission ends;
  already played speech cannot be recalled.
- Close the jitter buffer before closing its externally owned decoder.
  The jitter buffer does not share or close the decoder's native handle.

No full audio-device playout scheduler, clock-drift resampling, A/V sync,
or noise suppression is introduced here; those features require separate
integration/physical verification.

## Verification

Tests exercise initial reordering, duplicate and expired frame rejection,
capacity and forward jumps, bounded delay growth and reduction, scheduled
PLC, corrupt payload silence and recovery, long gaps, slow consumers,
receiver-age limits, PTT release flushing, and close behavior.
The native software integration test carries three actual Opus access
units through the existing simulated TDD/OFDM/MAC path, deliberately loses
the middle packet, and verifies decoded → concealed → decoded output with
the correct sequence and PCM size, without voice ARQ retransmission.
Native PLC requires libopus; its absence in an AI-only environment may
skip that native integration test. No physical RF or audio test is claimed.

All earlier source files and verified Conda environments are unchanged.
