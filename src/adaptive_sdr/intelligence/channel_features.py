"""Receiver-observable channel features from IQ and a fixed OFDM sounding probe.

No true channel labels, decoded payloads or simulator noise variance are
accepted by the feature extractor. Missing probe estimates are explicitly
masked, not interpreted as measurements of a perfect channel.
"""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.automatic_sync import AutomaticSync
from adaptive_sdr.intelligence.link_dataset import group_from_row


RAW_FIELDS = (
    "sample_power_db", "papr_db", "amplitude_cv", "fourth_moment",
    "dc_fraction", "iq_power_imbalance", "iq_circularity",
    "spectral_centroid_hz", "spectral_rms_bandwidth_hz",
    "spectral_entropy", "spectral_flatness", "autocorr_lag1",
    "autocorr_lag4", "autocorr_lag16", "autocorr_lag32",
)
PROBE_FIELDS = (
    "probe_detected", "probe_score", "cfo_estimate_hz",
    "channel_gain_mean", "channel_gain_cv", "channel_gain_min_ratio",
    "channel_gain_max_ratio", "channel_temporal_variation",
    "delay_mean_samples", "delay_rms_samples",
)
FEATURE_NAMES = RAW_FIELDS + PROBE_FIELDS
IDENTITY_FIELDS = ("group_id", "split")
EPS = 1e-15


def _iq(samples, sample_rate):
    x = np.asarray(samples, dtype=np.complex128)
    if x.ndim != 1 or len(x) < 64 or not np.isfinite(x).all():
        raise ValueError("expected at least 64 finite complex IQ samples")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("invalid sample rate")
    return x


def _correlation(x, lag):
    a, b = x[:-lag], x[lag:]
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(abs(np.vdot(a, b))/denom, 0., 1.)) if denom > 0 else 0.


def raw_features(samples, sample_rate=4e6):
    """Fixed-length, finite statistics of a received IQ window.

    Power is in sample units (not calibrated dBm); frequency units are Hz.
    Shape statistics are normalized by window RMS. No reference is needed.
    """
    x = _iq(samples, sample_rate)
    peak = float(np.max(abs(x)))
    if peak == 0:
        result = dict.fromkeys(RAW_FIELDS, 0.)
        result["sample_power_db"] = -300.
        return result
    scaled = x/peak
    p = float(np.mean(abs(scaled)**2))
    normalized = scaled/np.sqrt(p)
    a = abs(normalized)
    # Computing in dB directly avoids overflow in peak**2.
    power_db = max(-300., 20*math.log10(peak)+10*math.log10(p))
    spectrum = abs(np.fft.fft(normalized*np.hanning(len(x))))**2
    total = float(np.sum(spectrum))
    if total > 0:
        weights = spectrum/total
        freq = np.fft.fftfreq(len(x), d=1/sample_rate)
        center = float(np.sum(weights*freq))
        bandwidth = float(np.sqrt(np.sum(weights*(freq-center)**2)))
        entropy = float(-np.sum(weights*np.log(np.maximum(weights, EPS)))/np.log(len(x)))
        flatness = float(np.exp(np.mean(np.log(np.maximum(weights*len(x), EPS)))))
    else:
        center = bandwidth = entropy = flatness = 0.
    out = dict(sample_power_db=power_db, papr_db=float(10*np.log10(1/p)),
               amplitude_cv=float(a.std()/a.mean()), fourth_moment=float(np.mean(a**4)),
               dc_fraction=float(abs(normalized.mean())**2),
               iq_power_imbalance=float(np.mean(normalized.real**2-normalized.imag**2)),
               iq_circularity=float(abs(np.mean(normalized**2))),
               spectral_centroid_hz=center, spectral_rms_bandwidth_hz=bandwidth,
               spectral_entropy=float(np.clip(entropy, 0., 1.)),
               spectral_flatness=float(np.clip(flatness, 0., 1.)))
    out.update({f"autocorr_lag{lag}": _correlation(normalized, lag) for lag in (1, 4, 16, 32)})
    return out


def probe_waveform(fft_size=64, cp_length=16, training_blocks=4):
    """Known sync symbol followed by repeated full-channel training symbols."""
    if type(training_blocks) is not int or training_blocks < 2:
        raise ValueError("at least two training blocks required")
    if type(cp_length) is not int or not 0 <= cp_length < fft_size-2:
        raise ValueError("cyclic prefix too long for channel estimation")
    tx = AdvancedOFDMTransmitter(fft_size, cp_length)
    training = tx.training()
    return np.concatenate((training[:1], np.repeat(training[1:2], training_blocks, axis=0))).ravel()


def extract_features(samples, sample_rate=4e6, fft_size=64, cp_length=16,
                     training_blocks=4, threshold=.8):
    """Combine blind statistics and detected, known-probe channel estimates.

    Use the same capture window and probe configuration for training/deployment.
    Receiver estimates are unavailable if acquisition fails. In that case
    probe_detected is zero and all remaining probe columns are zero placeholders.
    """
    x = _iq(samples, sample_rate)
    result = raw_features(x, sample_rate)
    missing = dict.fromkeys(PROBE_FIELDS, 0.)
    reference = probe_waveform(fft_size, cp_length, training_blocks)
    sync = AutomaticSync(fft_size, cp_length, sample_rate, threshold)
    candidates = [d for d in sync.detect(x) if d.index+len(reference) <= len(x)]
    if not candidates:
        return dict(result, **missing)
    detection = max(candidates, key=lambda d: d.score)
    corrected = sync.correct(x, detection)[:len(reference)]
    width = fft_size+cp_length
    blocks = corrected.reshape(1+training_blocks, width)[1:, cp_length:]
    tx = AdvancedOFDMTransmitter(fft_size, cp_length)
    bins = np.sort(np.r_[tx.data_bins, tx.pilot_bins])
    # Full training uses unit symbols on every active subcarrier.
    response = tx.ofdm.demodulate(blocks)[:, bins % fft_size]
    h = np.mean(response, axis=0)
    mag = abs(h)
    mean_gain = float(mag.mean())
    h_power = float(np.mean(abs(h)**2))
    if mean_gain <= EPS or h_power <= EPS**2:
        return dict(result, **missing)
    temporal = float(np.sqrt(np.mean(abs(response-h)**2)/h_power))
    # Fit a CP-bounded impulse response to the observed active bins.
    # Fractional delays, noise and alignment error can bias these estimates.
    delays = np.arange(cp_length+1)
    basis = np.exp(-2j*np.pi*bins[:, None]*delays[None, :]/fft_size)
    taps = np.linalg.lstsq(basis, h, rcond=None)[0]
    tap_power = abs(taps)**2
    weights = tap_power/tap_power.sum()
    delay_mean = float(np.sum(weights*delays))
    delay_rms = float(np.sqrt(np.sum(weights*(delays-delay_mean)**2)))
    result.update(probe_detected=1., probe_score=float(detection.score),
                  cfo_estimate_hz=float(detection.cfo_hz), channel_gain_mean=mean_gain,
                  channel_gain_cv=float(mag.std()/mean_gain),
                  channel_gain_min_ratio=float(mag.min()/mean_gain),
                  channel_gain_max_ratio=float(mag.max()/mean_gain),
                  channel_temporal_variation=temporal, delay_mean_samples=delay_mean,
                  delay_rms_samples=delay_rms)
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite extracted feature")
    return result


def feature_vector(features):
    """Stable ordered float64 vector; metadata and labels are never selected."""
    x = np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float64)
    if x.shape != (len(FEATURE_NAMES),) or not np.isfinite(x).all():
        raise ValueError("invalid feature vector")
    return x


def simulate_probe(group):
    """Independent fixed-length sounding observation for a simulation group.

    Retain the simulated fading realization; draw separate additive noise
    for the probe. Use the existing channel simulator for clean/interfered IQ.
    This helper uses ground truth ONLY to simulate the observation.
    """
    # Common capture duration including a 16-sample guard, even in multipath.
    tx = np.pad(probe_waveform(), (0, 16))
    channel = group.channel
    clean = replace(channel, snr_db=None, interference_db=None).apply(tx)[:len(tx)]
    observed = replace(channel, snr_db=None).apply(tx)[:len(tx)]
    if channel.snr_db is not None:
        seed = int.from_bytes(hashlib.sha256(
            ("probe-noise-v1:"+group.group_id).encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        sigma = np.sqrt(np.mean(abs(clean)**2)*10**(-channel.snr_db/10)/2)
        observed += sigma*(rng.normal(size=len(observed))+1j*rng.normal(size=len(observed)))
    return observed


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_feature_dataset(input_csv, output_csv, source_commit):
    """One fixed-probe observation per group, joined by group_id (not row position)."""
    source, output = Path(input_csv), Path(output_csv)
    if source.resolve() == output.resolve() or output.suffix.lower() != ".csv":
        raise ValueError("choose a different CSV output")
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ValueError("source commit required")
    sidecar = output.with_suffix(".manifest.json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("feature dataset already exists")
    input_hash = _sha256(source)
    input_manifest = source.with_suffix(".manifest.json")
    provenance = json.loads(input_manifest.read_text(encoding="utf-8")) if input_manifest.exists() else None
    if provenance is not None and provenance.get("sha256") != input_hash:
        raise ValueError("input dataset hash mismatch")
    seen = {}
    counts = dict(train=0, validation=0, test=0)
    detected = rows = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        csv_tmp, json_tmp = Path(tmp)/"features.csv", Path(tmp)/"manifest.json"
        with source.open(newline="", encoding="utf-8") as f, csv_tmp.open("w", newline="", encoding="utf-8") as out:
            reader = csv.DictReader(f)
            writer = csv.DictWriter(out, fieldnames=IDENTITY_FIELDS+FEATURE_NAMES)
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
                values = extract_features(simulate_probe(group), group.channel.sample_rate)
                writer.writerow(dict(group_id=group.group_id, split=group.split, **values))
                detected += int(values["probe_detected"])
                counts[group.split] += 1
        if not seen:
            raise ValueError("input dataset contains no groups")
        if provenance is not None and (provenance.get("rows") != rows or provenance.get("groups") != len(seen)):
            raise ValueError("input manifest counts do not match dataset")
        metadata = dict(schema_version=1, source="simulation", source_commit=source_commit,
                        input_sha256=input_hash, input_source_commit=provenance.get("source_commit") if provenance else None,
                        sha256=_sha256(csv_tmp), groups=len(seen), input_rows=rows,
                        split_rows=counts, detected_groups=detected, feature_names=list(FEATURE_NAMES),
                        identity_fields=list(IDENTITY_FIELDS), numpy=np.__version__,
                        probe=dict(fft_size=64, cp_length=16, training_blocks=4, threshold=.8, guard_samples=16,
                                   noise="independent deterministic probe noise"))
        json_tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        if output.exists() or sidecar.exists():
            raise FileExistsError("output appeared during extraction")
        csv_tmp.replace(output)
        json_tmp.replace(sidecar)
    return metadata


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=repo, text=True).strip():
        raise RuntimeError("commit or restore source changes before extraction")
    print(json.dumps(write_feature_dataset(args.input, args.output, commit), indent=2))


if __name__ == "__main__":
    main()
