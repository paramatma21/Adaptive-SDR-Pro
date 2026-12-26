# Phase 8.3 — channel feature extraction

The feature module separates blind IQ statistics and known sounding-probe
estimates. It has no access to the true channel settings when extracting
features. There are 25 fixed-order numeric features:

- 15 blind features: log sample power, PAPR, normalized amplitude variation,
  fourth moment, DC fraction, I/Q power imbalance and circularity, spectral
  centroid, RMS bandwidth, entropy and flatness, and normalized correlation
  magnitudes at sample lags 1, 4, 16 and 32.
- 10 probe fields: detection flag, correlation score, CFO estimate, mean
  channel gain, normalized gain variation and minimum/maximum gain ratios,
  temporal variation of repeated channel estimates, mean and RMS delay in
  sample units from a CP-bounded least-squares impulse-response estimate.

A failed acquisition produces a zero detection flag and zero placeholders
for the remaining probe fields. Retain the detection flag in the model.
Zero placeholders are not physical estimates. Sample power is not calibrated
dBm, and estimated temporal variation can include noise, not just Doppler.
The spectral bandwidth is an RMS statistic, not a regulatory occupied
bandwidth measurement. SNR/SINR and EVM are addressed in later milestones.

## Common sounding observation and dataset join

The default sounding signal reuses the Phase 7 synchronization symbol and
four identical full-band training symbols (64 FFT bins, 16-sample cyclic
prefix). A 16-sample guard makes a fixed 416-sample receiver observation;
channel convolution is cropped to the fixed window. This is a simulation
reference, not yet an over-the-air sounding protocol. The Phase 7 receiver
and packet format are unchanged.

For each Phase 8.2 group, the simulator retains the fading realization and
draws independent additive noise for this fixed probe. It does not use a
future candidate's modulation, coding, decoded payload or packet outcome
to construct the observation. The same probe features join to all candidate
labels for that group. Raw IQ from an arbitrary capture can also be processed
with raw_features; the known-probe fields require this particular sounding
signal. Use matching sample rate, capture length and probe configuration
when deploying a model.

The feature CSV has only group_id, split, and the 25 feature columns.
The two identity columns are for joining and partitioning: exclude them
from model inputs. feature_vector uses an explicit allowlist and fixed
ordering, ignoring any extra metadata. The exporter checks group consistency,
deduplicates profiles, validates the input CSV's SHA-256 and counts when its
Phase 8.2 manifest is present, and saves a feature manifest with hashes,
source commits, feature definitions/order, group and detection counts.
It accepts a CSV without a manifest but records unknown input provenance;
prefer verified Phase 8.2 outputs. Group assignment remains unchanged.
Generated files in datasets/raw/ are ignored by Git.

## Run

From the root of a clean repository, set PYTHONPATH=src:

    python -m adaptive_sdr.intelligence.channel_features --input datasets/raw/phase8_smoke.csv --output datasets/raw/phase8_features.csv

Replace the input name with the actual Phase 8.2 CSV. A 180-row smoke
dataset from two groups produces two feature records; the full 79,200-row
default sweep produces 880 feature records. No model training or hardware
activation is performed in this milestone.
