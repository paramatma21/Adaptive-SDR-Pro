# Phase 10.6 — Low-latency voice packetization and transport

This milestone carries token-authorized raw Opus access units through the
existing point-to-point MAC. It uses stream 1, best-effort delivery, voice
QoS, and the existing FlowController/ARQ/fragmentation/TDD/OFDM path. No
Phase 9 MAC or PHY implementation is modified.

## Voice packet

`VoicePacket` has a canonical, network byte order, versioned 76-byte header:
magic/version/codec/reserved bits, established session identifier, sender
and receiver addresses, talk-spurt serial, source frame sequence, PTS,
sender-local capture timestamp, AudioConfig fields, and exact Opus payload
length. One SDU carries one complete Opus access unit. Header and payload
length, bounds, format and constant sequence-to-PTS offset are validated.
CRC/session/address checks remain the existing MAC's responsibility.
Neither a CRC nor a talk-spurt token is cryptographic authentication.

For the existing 512-byte example negotiated PDU:
512 − 96 bytes existing MAC/sequence overhead − 76-byte voice header =
340 bytes maximum Opus payload with the default **one-fragment** allowance.
The default 24 kbit/s / 20 ms codec target averages around 60 payload bytes,
not including any headers, and can vary by frame.

The sender may configure up to eight MAC fragments for a higher bitrate or
smaller PDU. This uses existing MAC fragmentation and reassembly, not a
second fragmentation protocol. The default is deliberately one fragment:
an incomplete fragmented best-effort packet cannot be decoded and may hold
receiver reassembly resources until the existing MAC timeout. No implicit
codec bitrate/format changes or unreliable-to-reliable promotion occur.

## Transmit admission and lifetime

`VoiceTransmitter` is bound to a PttController and the same session's
FlowController with voice QoS. It validates the current talk token and
original age deadline, bounds the in-flight application tracker, and
submits once through existing flow credit and congestion-window admission.
Denied, oversize, duplicate, or capacity-rejected voice is dropped, not
saved in a new application retry queue.

After flow admission, exact packet-ID coalescing in the existing TX queue
tightens each best-effort item's expiry to the original capture deadline
(or the existing QoS deadline if earlier). It does not generate new MAC
packets or refresh their lifetime. A rare staged admission is reconciled
by the adapter when the flow's staged batch is flushed: expired/released
items are discarded instead of becoming fresh. The sender should not
enable extra fragmentation merely to fit obsolete audio.

Application integration contract (all calls serialized with the existing MAC):

- Use this adapter for **all** voice submissions on stream 1. Credit,
  reliable PTT controls and other traffic continue to use the same flow,
  queue and ARQ objects. Submit each voice frame only once.
- Call maintain after local floor changes and in the normal TX loop. It
  discards obsolete queued voice packets, and reconciles staged voice.
  Do not independently flush voice-staged batches behind this adapter.
- Use prepare_next for normal MAC scheduling of all traffic. A prepared
  reservation is not permission to transmit in its future slot.
- At the actual reserved start, call eligible on the lease immediately
  before handing IQ to the real transport. Voice must be registered,
  have the current PTT token, and the entire reserved burst must end by
  both the original capture deadline and the local talk deadline.
- Always call complete with the real transport result. A failed/ineligible
  voice lease must not be handed to hardware. No asserted successful voice
  send is accepted without the adapter's timed lease check.

Releasing a button discards queued voice on maintenance and invalidates
already-prepared leases at the final check. It cannot retract a burst
already handed to hardware; do not schedule future voice IQ bypassing the
guard. This is software integration, not a physical RF safety mechanism.

## Receive admission and local timing

`VoiceReceiver` validates the stream-1 ServiceIndication after MAC
reassembly: correct active session, peer/destination, current receive
token, configured format, exact packet length, and local receive age.
The default 64-frame bitmap rejects duplicate/too-old sequences and
marks bounded reordered arrivals and forward gaps. A gap is not yet
proof of packet loss, because a delayed packet can still arrive.
Large sequence jumps use bounded work and memory.

A ReceivedVoice carries the reconstructed Opus EncodedFrame plus separate
**receiver-local** reception time. Sender capture timestamps stay
sender-local, and the sender's absolute deadline is never serialized or
interpreted against the peer's clock. A default 100 ms receiver queue age
is measured from local MAC reception, not end-to-end latency.

Eligible rechecks local receive age and token before consumption.
The optional decode_immediate helper is ordered-only and drops reordered,
duplicate or backward playback rather than feeding a persistent Opus
decoder out of order. It resets decoder state using the existing PttVoiceCodec
token gate. Proper timed reordering, jitter buffering, scheduled PLC,
clock recovery and audio-device playout are subsequent milestones.
No microphone, speaker, USRP or RF transmission is activated here.

## Verification

Tests exercise strict serialization, frame size and flow credit, actual
queue expiry coalescing, staged-batch cancellation, tracker bounds,
release and timeout at a reserved TX lease, stream/session/format
rejection, separate clock epochs, duplicate and bounded reordering.
The software TDD/OFDM test transmits best-effort voice SDUs and intentionally
loses a packet: later voice arrives with a gap and no ARQ retransmission.
A second native Opus test carries real compressed payloads through that
reference PHY/MAC in both directions, reassembles byte-exact Opus data,
and decodes PCM with matching frame sizes and metadata. Opus itself is
lossy; decoded PCM is not claimed bit-exact.

The only preceding multimedia change is an additive PTT talk-deadline
query and decode_received entry point. No existing package environment
or radio setting is changed.
