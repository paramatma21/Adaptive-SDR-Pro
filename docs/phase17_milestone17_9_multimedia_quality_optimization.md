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


## Validation results — PASS

User-run validation on the `asdr-sdr` environment:

- Focused codec and quality suite: **36 passed, 53 subtests passed in 5.45s**.
- Opus 1.5.2, 100-frame native in-memory self-test: 32.23:1 raw-to-packet compression; 23.832 kbit/s measured payload rate against 24 kbit/s configured; aligned correlation 0.9346; SNR 8.82 dB; MSE 6,564,296.95; peak absolute error 4,105; mean encode/decode 0.287/0.101 ms per frame.
- H.264, 60 synthetic 320×240 frames at 15 fps: PASS; PSNR 32.87 dB; 246.23:1 raw-to-encoded compression; measured encoded bitrate 112.29 kbit/s against 200 kbit/s target; encode/decode 1.580/0.380 ms per frame; codec round-trip 510.34 fps.

These results validate native software codec behavior and quality metrics for the stated synthetic inputs. They do not establish quality over a live wireless link or B210 RF hardware.

These are native in-memory codec tests over synthetic media. They do not
measure camera/microphone capture, wireless transport visual/audio quality,
RF packet loss, or B210 over-the-air performance.
