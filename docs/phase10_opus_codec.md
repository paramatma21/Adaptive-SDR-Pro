# Phase 10.4 — Persistent Opus audio compression

`adaptive_sdr.multimedia.opus_codec` provides `OpusEncoder` and
`OpusDecoder`, compatible with the Phase 10.1 frame interfaces and Phase 10.3
PCM source/sink. It uses native libopus through Python's standard ctypes,
with a persistent encoder and decoder instance and bounded reusable native
buffers. No per-frame process launch, media file, sound device or radio
operation is involved.

On Windows the loader looks for known libopus DLL names in the active
Python/Conda environment, including Library/bin. It does not fall back to a
different Radioconda environment or load a bare DLL from the current
directory. Unix platforms prefer the active environment library, then
normal system library discovery. Missing or incompatible libraries are
reported as OpusUnavailable. The already approved libopus package in
asdr-sdr is used; no package installation or environment change is added.

## Defaults and configuration

| Parameter | Default |
| --- | --- |
| PCM | 48 kHz, mono, signed PCM16LE |
| Frame duration | 20 ms (960 samples, 1920 bytes) |
| Codec target | 24 kbit/s |
| Application | Voice (OPUS_APPLICATION_VOIP) |
| Complexity | 5 (configurable 0–10) |
| Rate control | Constrained VBR (configurable VBR or CBR) |

AudioConfig supports 8, 12, 16, 24 and 48 kHz; one or two channels;
10, 20, 40 or 60 ms frames; and configurable target bitrate within its
validated range. OpusOptions also permits audio and restricted-low-delay
application profiles. Libopus may adapt or clamp its effective bitrate
internally. The encoder exposes the reported effective bitrate and lookahead.
The configuration remains fixed for this codec instance: a negotiated live
format/rate switch is separate work.

## Packet and loss handling

- Encode consumes exactly one PCM16Frame and returns one raw Opus EncodedFrame.
  Decode returns one PCM16Frame preserving the logical sequence, PTS, duration
  and capture metadata. This is not an Ogg file format or an on-air MAC packet.
- Compression is lossy. Logical timestamps and frame sizes are preserved,
  but PCM samples are not bit-exact. Codec lookahead/delay is measured in
  samples and reported, not silently treated as zero; future synchronized
  playout must account for it. No file-style end padding is emitted on flush.
- Raw compressed packets are bounded at 4000 bytes for the supported
  multi-frame durations. The decoder validates length, format and declared
  sample duration before native decoding. Header checks/Opus decode cannot
  detect every possible corrupted payload; MAC integrity checks still apply.
- Forward sequence/PTS discontinuities reset codec state without producing
  unlimited synthesized frames. Duplicates, backwards sequences or
  overlapping time positions are rejected. A new talk spurt/session can
  explicitly reset codec history.
- For a known missing next contiguous frame, `conceal(stamp)` invokes native
  Opus packet-loss concealment (PLC) for one configured frame. This is an
  approximation, not recovery of the original missing speech. The later
  jitter buffer and transport decide when concealment is needed. In-band
  FEC and adaptive live-rate negotiation are not implemented here.
- Close is idempotent and context managers release native handles. Codec
  calls on a single instance must be serialized.

## Actual native test

Run from the project root with the SDR environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run --no-capture-output -n asdr-sdr python -m adaptive_sdr.multimedia.opus_codec --self-test
```

This encodes and decodes a deterministic in-memory test signal, validates
all sample counts and exact frame metadata, and checks aligned signal
correlation and compression using actual libopus. The report includes
payload-only bitrate, compression ratio, lookahead and mean codec execution
time. These exclude MAC/PHY overhead, radio retransmission, sound-device
buffering, and other application latency. The test does not play or record
anything. Its measurements are local to the tested configuration and CPU.

Unit tests cover all 40 sample-rate/channel-count/frame-duration combinations,
CBR and high-bitrate multiframe packets, constrained VBR, explicit PLC,
invalid packets, ordering and native lifecycle. Native tests skip only
when libopus is unavailable; the dedicated SDR self-test must succeed before
milestone validation. The AI-only environment may not have libopus by
design. No physical audio or USRP testing is claimed.
