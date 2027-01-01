# Phase 17.9 — Multimedia quality optimization

## Implementation

Added objective, timestamp-aligned PCM quality measurements to the native Opus
software self-test:

- Aligned signal correlation.
- Signal-to-noise ratio (SNR) in dB.
- Mean squared error (MSE).
- Peak absolute sample error.

The measurements use the existing Opus lookahead alignment and warm-up
exclusion, so codec delay is not incorrectly counted as distortion. Existing
Opus bitrate, complexity, packet format, encoder/decoder behavior and PLC
policy are unchanged. The H.264 benchmark already measures RGB24 round-trip
PSNR, encoded bitrate, compression ratio, encode/decode time and frame
completeness; these metrics remain part of the same multimedia quality review.

## Validation

Run focused quality, native Opus and H.264 tests:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_phase17_multimedia_quality.py tests/test_opus_codec.py tests/test_h264_codec.py
```

Run the audio quality benchmark:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m adaptive_sdr.multimedia.opus_codec --self-test --frames 100
```

Run the video quality benchmark:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m adaptive_sdr.multimedia.h264_codec --frames 60 --width 320 --height 240 --fps 15 --bitrate 200000 --gop 30 --preset veryfast
```

Validation is pending until the test suite and both codec benchmarks complete.
These are native in-memory codec tests over synthetic media. They do not
measure camera/microphone capture, wireless transport visual/audio quality,
RF packet loss, or B210 over-the-air performance.
