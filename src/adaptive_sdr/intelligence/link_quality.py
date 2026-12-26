"""Receiver-side SNR/SINR estimation from known reference and sounding IQ.

A single arbitrary received waveform cannot uniquely separate noise and
interference. Use a calibrated noise-only capture where available, or the
explicit sparse-interference noise-floor approximation for the OFDM probe.
"""
import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.automatic_sync import AutomaticSync
from adaptive_sdr.intelligence.channel_features import probe_waveform, simulate_probe, _sha256
from adaptive_sdr.intelligence.link_dataset import group_from_row

QUALITY_FIELDS = (
    "quality_detected", "snr_available", "snr_estimate_db", "sinr_estimate_db",
    "signal_power_estimate", "noise_power_estimate", "interference_power_estimate",
    "impairment_power_estimate",
)
POWER_FLOOR = 1e-15
DB_LIMIT = 150.


def _vector(samples, minimum=2):
    x = np.asarray(samples, dtype=np.complex128)
    if x.ndim != 1 or x.size < minimum or not np.isfinite(x).all():
        raise ValueError("expected finite complex IQ vector")
    return x


def _power(x):
    p = float(np.mean(abs(x)**2))
    if not math.isfinite(p):
        raise ValueError("nonfinite sample power")
    return p


def _ratio_db(signal, impairment):
    return float(np.clip(10*(math.log10(max(signal, POWER_FLOOR))-
                             math.log10(max(impairment, POWER_FLOOR))), -DB_LIMIT, DB_LIMIT))


@dataclass(frozen=True)
class QualityEstimate:
    detected: bool
    signal_power: float = 0.
    impairment_power: float = 0.
    noise_power: float | None = None
    noise_method: str = "unavailable"

    @property
    def snr_db(self):
        if not self.detected or self.noise_power is None:
            return None
        return _ratio_db(self.signal_power, self.noise_power)

    @property
    def sinr_db(self):
        return _ratio_db(self.signal_power, self.impairment_power) if self.detected else None

    @property
    def interference_power(self):
        if not self.detected or self.noise_power is None:
            return None
        return max(0., self.impairment_power-self.noise_power)

    def features(self):
        """Numeric model features, with masks for missing measurement."""
        return dict(quality_detected=float(self.detected), snr_available=float(self.snr_db is not None),
                    snr_estimate_db=self.snr_db if self.snr_db is not None else 0.,
                    sinr_estimate_db=self.sinr_db if self.sinr_db is not None else 0.,
                    signal_power_estimate=self.signal_power,
                    noise_power_estimate=self.noise_power if self.noise_power is not None else 0.,
                    interference_power_estimate=self.interference_power if self.interference_power is not None else 0.,
                    impairment_power_estimate=self.impairment_power)


def _quality(signal, residual, noise, method):
    if not math.isfinite(signal) or not math.isfinite(residual) or signal < 0 or residual < 0:
        raise ValueError("invalid power estimate")
    if noise is not None:
        if not math.isfinite(noise) or noise < 0:
            raise ValueError("invalid noise power estimate")
        # Statistical uncertainty can give a noise estimate above residual power.
        # Enforce a physically nonnegative interference estimate.
        residual = max(residual, noise)
    return QualityEstimate(True, signal, residual, noise, method)


def estimate_aligned(received, reference, noise_only=None):
    """Estimate power ratios for a known aligned reference and flat channel.

    Fit the unknown single complex channel coefficient by least squares.
    Residual includes noise, interference and model mismatch. A separate
    noise-only capture at the same gain/bandwidth is needed to separate SNR.
    """
    y, x = _vector(received), _vector(reference)
    if y.shape != x.shape:
        raise ValueError("reference length mismatch")
    energy = float(np.vdot(x, x).real)
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError("zero or invalid reference energy")
    if _power(y) == 0:
        return QualityEstimate(False)
    fitted = x*(np.vdot(x, y)/energy)
    residual = _power(y-fitted)*len(y)/(len(y)-1)
    noise = _power(_vector(noise_only)) if noise_only is not None else None
    # A one-complex-parameter fit absorbs one noise degree of freedom.
    correction = (noise if noise is not None else residual)/len(y)
    signal = max(0., _power(fitted)-correction)
    return _quality(signal, residual, noise, "calibrated" if noise is not None else "unavailable")


def estimate_probe_quality(samples, sample_rate=4e6, fft_size=64, cp_length=16,
                           training_blocks=4, threshold=.8, noise_only=None,
                           sparse_interference=True):
    """Estimate effective OFDM training SINR and optionally thermal SNR.

    FFT of disjoint repeated-training differences removes a static channel.
    Median residual bin power / ln(2) estimates white complex-Gaussian noise
    under spectrally sparse interference. This approximation is NOT valid
    for arbitrary wideband interference or rapidly varying channels.
    A provided noise-only capture takes priority over the approximation.
    """
    y = _vector(samples, minimum=64)
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("invalid sample rate")
    if type(sparse_interference) is not bool:
        raise ValueError("sparse_interference must be boolean")
    noise = _power(_vector(noise_only)) if noise_only is not None else None
    reference = probe_waveform(fft_size, cp_length, training_blocks)
    sync = AutomaticSync(fft_size, cp_length, sample_rate, threshold)
    candidates = [d for d in sync.detect(y) if d.index+len(reference) <= len(y)]
    if not candidates:
        return QualityEstimate(False)
    detection = max(candidates, key=lambda d: d.score)
    corrected = sync.correct(y, detection)[:len(reference)]
    width = fft_size+cp_length
    blocks = corrected.reshape(1+training_blocks, width)[1:, cp_length:]
    # Refine coarse preamble CFO with all repeated training symbols.
    # This assumes residual CFO is inside half the training repetition rate.
    rotation = np.vdot(blocks[:-1], blocks[1:])
    fine = float(np.angle(rotation)*sample_rate/(2*np.pi*width))
    t = np.arange(len(corrected))/sample_rate
    corrected = corrected*np.exp(-2j*np.pi*fine*t)
    blocks = corrected.reshape(1+training_blocks, width)[1:, cp_length:]
    tx = AdvancedOFDMTransmitter(fft_size, cp_length)
    observed = tx.ofdm.demodulate(blocks)
    bins = np.sort(np.r_[tx.data_bins, tx.pilot_bins])
    delays = np.arange(cp_length+1)
    basis = np.exp(-2j*np.pi*bins[:, None]*delays[None, :]/fft_size)
    mean_response = observed[:, bins % fft_size].mean(axis=0)
    taps = np.linalg.lstsq(basis, mean_response, rcond=None)[0]
    fitted = np.zeros(fft_size, dtype=complex)
    fitted[bins % fft_size] = basis@taps
    # Fit only CP-limited channel coefficients, not arbitrary per-bin interference.
    residual = _power(observed-fitted)*(observed.size/(observed.size-len(delays)))
    method = "calibrated" if noise is not None else "unavailable"
    if noise is None and sparse_interference:
        pair_count = training_blocks//2
        difference = (observed[1:2*pair_count:2]-observed[:2*pair_count:2])/np.sqrt(2)
        noise = float(np.median(abs(difference)**2)/np.log(2.))
        method = "sparse_spectral_median"
    correction = (noise if noise is not None else residual)*len(delays)/observed.size
    signal = max(0., _power(fitted)-correction)
    return _quality(signal, residual, noise, method)


def quality_vector(features):
    x = np.asarray([features[name] for name in QUALITY_FIELDS], dtype=np.float64)
    if x.shape != (len(QUALITY_FIELDS),) or not np.isfinite(x).all():
        raise ValueError("invalid quality feature vector")
    return x


def write_quality_dataset(input_csv, output_csv, source_commit, sparse_interference=True):
    """One quality record per Phase 8.2 realization; no outcome/metadata inputs."""
    source, output = Path(input_csv), Path(output_csv)
    if source.resolve() == output.resolve() or output.suffix.lower() != ".csv":
        raise ValueError("choose a different CSV output")
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ValueError("source commit required")
    sidecar = output.with_suffix(".manifest.json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("quality dataset already exists")
    input_hash = _sha256(source)
    input_manifest = source.with_suffix(".manifest.json")
    provenance = json.loads(input_manifest.read_text(encoding="utf-8")) if input_manifest.exists() else None
    if provenance is not None and provenance.get("sha256") != input_hash:
        raise ValueError("input dataset hash mismatch")
    seen = {}
    counts = dict(train=0, validation=0, test=0)
    detected = available = rows = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        csv_tmp, json_tmp = Path(tmp)/"quality.csv", Path(tmp)/"manifest.json"
        with source.open(newline="", encoding="utf-8") as f, csv_tmp.open("w", newline="", encoding="utf-8") as out:
            reader = csv.DictReader(f)
            writer = csv.DictWriter(out, fieldnames=("group_id", "split")+QUALITY_FIELDS)
            writer.writeheader()
            for row in reader:
                rows += 1
                group = group_from_row(row)
                if group.split not in counts:
                    raise ValueError("invalid group split")
                if group.group_id in seen:
                    if seen[group.group_id] != group:
                        raise ValueError("conflicting metadata within group")
                    continue
                seen[group.group_id] = group
                estimate = estimate_probe_quality(simulate_probe(group), group.channel.sample_rate,
                                                  sparse_interference=sparse_interference)
                writer.writerow(dict(group_id=group.group_id, split=group.split, **estimate.features()))
                detected += int(estimate.detected)
                available += int(estimate.snr_db is not None)
                counts[group.split] += 1
        if not seen:
            raise ValueError("input dataset contains no groups")
        if provenance is not None and (provenance.get("rows") != rows or provenance.get("groups") != len(seen)):
            raise ValueError("input manifest counts do not match dataset")
        metadata = dict(schema_version=1, source="simulation", source_commit=source_commit,
                        input_sha256=input_hash, input_source_commit=provenance.get("source_commit") if provenance else None,
                        sha256=_sha256(csv_tmp), groups=len(seen), input_rows=rows, split_rows=counts,
                        detected_groups=detected, snr_available_groups=available, feature_names=list(QUALITY_FIELDS),
                        identity_fields=["group_id", "split"], numpy=np.__version__,
                        noise_method="sparse_spectral_median" if sparse_interference else "unavailable",
                        probe=dict(fft_size=64, cp_length=16, training_blocks=4, guard_samples=16, threshold=.8))
        json_tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        if output.exists() or sidecar.exists():
            raise FileExistsError("output appeared during estimation")
        csv_tmp.replace(output)
        json_tmp.replace(sidecar)
    return metadata


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sinr-only", action="store_true", help="disable sparse-interference noise assumption")
    args = p.parse_args(argv)
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=repo, text=True).strip():
        raise RuntimeError("commit or restore source changes before estimation")
    print(json.dumps(write_quality_dataset(args.input, args.output, commit, not args.sinr_only), indent=2))


if __name__ == "__main__":
    main()
