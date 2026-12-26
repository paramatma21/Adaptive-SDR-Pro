# Phase 8.4 — receiver-side SNR/SINR

SNR is desired received power / thermal noise power. SINR is desired power /
(noise + interference power). This reference implementation estimates effective
SINR: the residual can include multipath model error, residual synchronization,
time-varying channels and hardware distortion, not just RF interference.

## Estimators

- estimate_aligned: least-squares fit of a complex flat-channel coefficient
  to known aligned reference samples. It estimates effective SINR from
  residual power and can separate noise using a separate calibrated
  noise-only capture taken with the same sample rate, filtering and receiver gain.
  With no noise-only capture the SNR is explicitly unavailable.
- estimate_probe_quality: reuses the Phase 8.3 known sounding waveform and
  Phase 7 acquisition. It refines residual CFO from repeated training
  symbols and fits a CP-bounded channel response on the active OFDM bins.
  The residual across all useful FFT bins estimates total impairment power.
  Degrees-of-freedom adjustments reduce channel-fit noise bias.
- A separate calibrated noise-only capture takes priority. If unavailable,
  an optional spectral median of disjoint differences of repeated training
  symbols approximates white Gaussian noise power (median divided by ln 2).
  Static channel terms cancel; spectrally sparse interference affects few
  bins. This is an approximation, not universal separation. Wideband
  interference, fast fading, strong residual CFO or non-Gaussian noise can
  bias the noise estimate. Disable the approximation with
  sparse_interference=False (CLI --sinr-only) when assumptions are not met.
- Estimated interference power is the nonnegative excess residual above
  estimated noise; it may include distortion. Noise can statistically exceed
  total residual, in which case total residual is clamped to at least noise.
  Coherent interference that projects onto the fitted channel can be
  underestimated. Power values are in arbitrary sample units, not dBm.
- Ratios use finite floors and are bounded at +/-150 dB for numerical
  stability. The floor is not a physical receiver sensitivity. Acquisition
  failure returns unavailable metrics; model-facing numeric zero placeholders
  are accompanied by quality_detected and snr_available flags.

Training-window ratios are not generally identical to the nominal simulation
SNR, which is defined over the complete probe including synchronization and
guard samples. Tests use simulator-only known signal, noise variance and
interference power in the useful training window as reference. The estimator
does not access those values.

## Dataset export

Use the exact same fixed observation as Phase 8.3 for each channel group.
The CSV has group_id, split and eight numeric quality feature fields:
detection/availability masks, SNR and effective SINR in dB, desired signal
power, noise power, excess interference/distortion power and total impairment
power. Join on group_id to Phase 8.3 features and Phase 8.2 candidate outcomes;
do not include identifiers or split in model inputs. Failed acquisitions
remain in the dataset. The output manifest includes source/input hashes,
feature schema, split counts and detection/availability counts. The source
dataset manifest is checked when present, and outputs are not overwritten.

From a clean repository with PYTHONPATH=src, run:

    python -m adaptive_sdr.intelligence.link_quality --input datasets/raw/phase8_smoke.csv --output datasets/raw/phase8_quality.csv

Replace the input name with the real Phase 8.2 CSV. Use --sinr-only for a
dataset without the sparse-interference SNR approximation. No hardware is
required. Calibration, detection and performance on real RF channels remain
to be evaluated. Phase 8.5 will add EVM quality measurements independently.
