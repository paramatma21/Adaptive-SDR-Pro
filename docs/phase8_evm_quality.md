# Phase 8.5 — EVM-based channel quality

Error vector magnitude (EVM) measures the difference between observed symbols
and known ideal reference symbols. RMS EVM is the square root of total error
energy divided by total reference energy; percent is 100 times RMS EVM;
EVM dB is 20 log10(RMS EVM). Lower EVM indicates better agreement. The dB
display uses a numerical floor of 1e-15 RMS (not a physical specification).

## Implementation

* measure_evm accepts aligned reference and received symbols, returns RMS,
  peak, 95th-percentile normalized error magnitude, percent and dB. It is
  modulation-independent; tests cover all ten Phase 7 integrated modes.
  It does not estimate an unknown modulation or synchronize arbitrary IQ.
* estimate_probe_evm reuses the Phase 8.3 known 416-sample sounding
  observation and Phase 7 acquisition, with repeated-training CFO
  refinement. The common synchronization estimate uses all blocks.
  The CP-bounded channel estimate is fitted on alternating training blocks
  and EVM is evaluated on the opposite parity, then the roles are reversed.
  This avoids reporting the optimistic residual of a self-fitted channel.
* Received-domain EVM is weighted by predicted signal energy across active
  subcarriers. Equalized EVM uses the unit training symbols as the reference
  and reports per-subcarrier RMS and the 95th percentile across available
  subcarriers. Carriers with estimated gain below 10% of channel RMS gain
  (default) are excluded from equalized EVM to prevent unstable division.
  Coverage reports the retained fraction of symbol-bin observations. Missing
  per-bin values are None; an excluded fade is not a perfect measurement.
* Failed acquisition or unusable estimates yield unavailable fields.
  Model-facing zero placeholders are paired with availability flags.
  With perfect acquisition and known symbols, noise-free static channels
  can have near-zero EVM; real EVM also includes noise, interference,
  synchronization and channel-estimation errors. EVM does not uniquely
  identify the cause, nor is its reciprocal a universally valid SNR estimate.

## Dataset

The feature CSV contains group_id, split and six numeric EVM features:
availability, RMS EVM, equalized availability, equalized RMS, equalized
95th-percentile subcarrier RMS, and equalized coverage. Join by group_id
to Phase 8.2 candidate outcomes and Phase 8.3/8.4 observations. Do not use
the identity columns as model inputs. The same candidate-independent
sounding IQ is regenerated once per group; no decoded payload, oracle
noise power or candidate outcomes enter feature extraction. Input and output
hashes and the probe configuration are saved in the sidecar manifest; existing
files are not overwritten. Per-carrier diagnostics and percent/dB are
available through the API, rather than duplicated in model features.

Run in the SDR environment from the clean repository root with PYTHONPATH=src:

    python -m adaptive_sdr.intelligence.evm_quality --input datasets/raw/phase8_smoke.csv --output datasets/raw/phase8_evm.csv

Use the actual Phase 8.2 input filename. The smoke dataset yields one feature
row for each of its two groups. No new packages or hardware activation
are required. These are simulated reference results; real RF calibration,
sounding transport, and hardware EVM validation are pending.
