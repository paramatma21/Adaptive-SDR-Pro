# Phase 10.10 — Low-latency H.264 video compression and decompression

The Phase 10 RGB24 video-source contract now feeds a persistent PyAV
libx264 encoder. The matching PyAV FFmpeg H.264 decoder returns RGB24
frames. The encoded object is a complete raw Annex B AVC access unit
with its original local FrameStamp and keyframe flag; it is **not** an
MP4 container, a file fragment or a MAC packet. No camera, screen,
speaker, USRP, network or external process is opened by these codecs.

## Defaults

| Parameter | Value |
| --- | --- |
| Resolution and frame rate | 320 × 240, 15 fps (existing VideoConfig) |
| Target video bitrate | 200,000 bit/s (existing VideoConfig) |
| Encoder | PyAV libx264, CPU |
| Decoder | PyAV native H.264, CPU |
| Pixel format | YUV420P, baseline profile |
| Speed preset | veryfast, configurable |
| Latency tune | zerolatency |
| Maximum B-frames | 0 |
| GOP | 30 frames, approximately 2 seconds at the default rate |
| In-band keyframe headers | SPS and PPS repeated before IDR slices |
| Codec threads | 2, configurable |
| Pending metadata | At most 4 frames per codec by default |
| Access unit limit | At most 4 MiB, configurable downward |

Bitrate is a target, not a hard per-frame or per-second bound. IDR
frames can be significantly larger than predicted average size. The
later video packetizer and adaptive-rate controller must account for
MAC geometry, bandwidth, loss and deadline pressure. No NVENC/GPU
acceleration is claimed or enabled; the RTX 3050 and its drivers can
be evaluated in later hardware/optimization work.

## Interface and timing

```python
from adaptive_sdr.multimedia.h264_codec import H264Encoder, H264Decoder

with H264Encoder(config) as encoder, H264Decoder(config) as decoder:
    # raw_frame: a matching RGB24Frame from the source
    for access_unit in encoder.encode(raw_frame):
        for decoded_rgb in decoder.decode(access_unit):
            # Pass decoded_rgb to the later video renderer.
            pass

    for access_unit in encoder.flush():
        decoder.decode(access_unit)  # consume returned frames in an application
    remaining = decoder.flush()
```

Calls return tuples of zero or more frames because a native codec can
buffer output. Consume all returned frames, including drain output.
close() discards pending data, rather than implicitly draining; flush()
is explicit and terminal. Codec instances are single-owner and calls
must be serialized. After a fatal codec failure the instance cannot
resume; create a fresh encoder/decoder pair as appropriate.

The encoder and decoder use the configured reciprocal frame rate as
their native timestamp unit, with ticks relative to the first submitted
sequence. Fixed cadence with rational-rate integer frame boundaries,
nonzero presentation offset and skipped source sequences are supported.
The exact original FrameStamp is retained in bounded pending metadata
and restored from the native output timestamp. Duplicate, backward,
inconsistent-format and inconsistent-cadence inputs are rejected before
admission. The public RGB24Frame abstraction can also express arbitrary
variable frame durations, but this fixed-cadence codec adapter does not
accept them. The existing video sources perform rate normalization.

Annex B validation checks start codes, NAL header flags/types, access-unit
size, ordinary IDR or non-IDR VCL slices, in-band SPS/PPS for IDRs and
agreement with the outer keyframe flag. It does not parse every slice
header or fully validate H.264 syntax. The decoder requires an IDR
initially. A malformed midstream unit or native error fails closed.
A legitimate source-sequence gap is not necessarily a lost network
packet, so numerical gaps are not treated as proof of decoder reference
loss. Reference-loss notification, decoder restart, explicit keyframe
requests and recovery policy are Phase 10.11. The input decoder is not
a sandbox; native H.264 allocations may occur before the negotiated
output size check. Do not interpret the framing check as a security
guarantee for hostile bitstreams.

## Native benchmark on the personal laptop

Run in the installed SDR environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run --no-capture-output -n asdr-sdr python -m adaptive_sdr.multimedia.h264_codec --frames 60
```

This uses only deterministic synthetic video from Phase 10.9. It verifies
that the native codecs return every frame with matching metadata and
reports raw RGB and compressed byte counts, compression ratio, effective
encoded bitrate, keyframes, PSNR and software codec round-trip FPS.
Codec timings include RGB/YUV conversion and native flush, but exclude
source generation, transport, radio, display and quality-metric analysis.
The result is a codec benchmark, not measured live wireless latency or
goodput. H.264 is lossy; RGB bytes are not expected to be identical.

## Validation

Contract tests cover bounded Annex B parsing, native timestamp mapping,
gapped sequences, fractional frame rate, metadata, IDR gating, delayed
outputs and explicit flush, malformed frames, dimensions/format,
pending capacity, native failures and close. One injected PyAV API test
also verifies the requested native settings and packet timestamp flow.

A real local FFmpeg/libx264 fixture encodes eight original RGB24
frames with the corresponding low-delay settings, verifies actual
periodic IDR units with SPS/PPS, decodes the Annex B bytes and checks
output count and compression. The fixture uses AUD separators for the
test, not as a production container. Two further tests exercise the
actual PyAV production codec, including a fractional frame rate and
sequence gaps. They explicitly skip if PyAV is absent. The Windows
milestone verification runs the native benchmark as a required
separate command in asdr-sdr, so an optional test skip cannot falsely
claim a native pass.

No dependency installation or earlier source/PHY/MAC change is
required. Video packetization, receiver rendering, recovery, adaptive
bitrate and A/V sync remain later milestones.
