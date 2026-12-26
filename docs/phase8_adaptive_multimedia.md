# Phase 8.19 — End-to-end AI-adaptive multimedia simulation

## What is implemented

A byte-exact image, audio and video file transfer across the Phase
7 OFDM transmitter/receiver, driven by the frozen, validation-selected
Phase 8.16 ACM policy, Phase 8.17 resident inference and Phase 8.18
fresh-feedback controller. The CLI binds all three previous reports,
dataset, bundle and benchmark/decision artifacts by SHA-256. It never
reselects a model, fabricates bytes, retrains on the test set or chooses
channels using known packet outcomes.

This milestone is simulated sequential file transfer, not a live
camera, microphone, codec, duplex radio or hardware implementation.

### Packetization and receiver

The exact trained packet length and sample rate are retained;
there is no model extrapolation to a larger multimedia payload.
Choose a matching context with the most held-out groups, prefer
4 MS/s and then larger payloads to break ties, or specify
`--packet-bytes` and `--sample-rate` explicitly. Use all groups
in that context. The default reference may contain only 8-byte
payloads: the in-band 46-byte versioned manifest spans multiple
packets, so even a tiny calibrated context can carry media.
The manifest includes magic, version, type, byte length and full
SHA-256 digest. Pad only the last block to the trained packet length.
The existing PHY CRC-protected frame sequence identifies every block.

The receiver owns its next sequence and accepts only contiguous
CRC-validated received frames; identical repeats are idempotent.
It parses the manifest from received bytes and independently checks
expected packet count, length, zero padding and full SHA-256. The
test compares reconstructed bytes to the original **after** reception;
ACKs do not depend on this source-byte oracle. Each file is an
isolated session starting at sequence zero; concurrent file
multiplexing and session establishment are not implemented.

### Sounding, rate selection and retries

Cycle all held-out channel parameter groups in sorted group-id order,
with reproducible new seeds for each sounding/data opportunity.
This is a new synthetic realization of the held-out parameter schedule,
not a replay of the recorded packet labels or a new independent
experimental dataset. The selection API receives only fresh measured
receiver features. Decode with the Phase 8.18 estimated probe variance,
not true simulator SNR. No transmission is allowed when the controller
abstains. In-process local ACK/NACK enables bounded stop-and-wait;
24 sounding opportunities per packet by default, configurable up to 256.
A missed packet exhausts its budget and ends that media session, rather
than guessing its bytes. Continue the other media sessions and save
diagnostics even if one fails; the CLI exits nonzero in that case.

For reproducibility a logical 5 ms feedback delay is used, as in
Phase 8.18. There is no modeled real feedback transport, ACK error,
ACK airtime, propagation delay or real scheduling deadline. Report
data-only and probe-inclusive RF airtime estimates separately from
host processing rate. Counters distinguish attempted packet errors,
no-transmission decisions, ACKs, actual profile changes and file
recovery. Those airtime rates are not measured hardware throughput.

### Running with previous artifacts

```powershell
python -m adaptive_sdr.intelligence.adaptive_multimedia --input datasets/raw/acm_reference_<stamp>.csv --comparison results/runs/model_comparison_<stamp> --inference results/runs/inference_<stamp> --rate-run results/runs/adaptive_rate_<stamp> --output results/runs/adaptive_multimedia_<stamp> --device auto --phy-backend cpu
```

No new dependencies. The existing GPU parity evidence is required to
enable CUDA inference for the selected ANN; classical policies remain
on CPU. The default PHY backend is CPU, independent of ACM device.
The previous feedback maximum age is retained.

Three tiny original valid test fixtures are generated automatically:
8x8 grayscale PNG, 50 ms 8-kHz mono PCM WAV reference signal and four
8x8 YUV4MPEG2 video frames. They are intentionally small to keep an
8-byte packet-context run practical. A Y4M player/FFmpeg can inspect
the raw video. Optional `--image`, `--audio`, `--video` accept local
media files up to 65,536 bytes per file for controlled simulation
(no codec conversion or media validation). Larger transfers require
a larger benchmark budget and realistic packet-length calibration.

Outputs are the source and recovered files, `report.json` and
`attempts.csv`. Incomplete or digest-invalid sessions do not produce
a recovered file. Output directories cannot be overwritten.
Only all-three exact recovery prints the milestone PASS.

## Local CPU validation

Eight tests cover exact packetization from 1-byte to larger contexts,
manifest/padding/digest rejection, duplicate ACK and ordering, valid
media fixtures, unsupported contexts, deterministic independent seeds,
bounded outage handling, real OFDM transfers, learned decision-tree
transport and artifact hash verification.

Independent local smoke: 1,024 generated PHY trials, 64 channel
groups, 8-byte payload/4 MS/s, 4 modulation schemes and 4 native FEC
profiles over AWGN and multipath. A threshold-only comparison selected
the eligible threshold controller on validation, not the user's
frozen model winner. All eight held-out parameter groups were cycled
with new seeds.

| Media | Payload bytes | ACKed / packets | RF attempts | No-transmit opportunities | Exact SHA-256 |
|---|---:|---:|---:|---:|---|
| PNG image | 105 | 19/19 | 19 | 6 | Yes |
| WAV signal | 444 | 62/62 | 62 | 21 | Yes |
| Y4M video | 446 | 62/62 | 63 | 20 | Yes |

143 of 143 fragments were received in 144 actual simulated
transmissions, with 47 sounding opportunities where transmission was
withheld; the video required one NACK/retry. FFprobe also identified
all three formats. This is a limited CPU demonstration, not a full
media-streaming benchmark. The user's larger frozen model pipeline
and Windows/CUDA tests remain to be run.
