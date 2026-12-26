"""Known-reference and cross-validated OFDM sounding EVM measurements.

The feature path consumes only received IQ and a public sounding waveform.
It does not consume simulation parameters, decoded payloads or outcome labels.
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

from adaptive_sdr.intelligence.channel_features import probe_waveform, simulate_probe, _sha256
from adaptive_sdr.intelligence.link_dataset import group_from_row
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.automatic_sync import AutomaticSync

EVM_FIELDS = (
    "evm_available", "evm_rms", "evm_equalized_available",
    "evm_equalized_rms", "evm_equalized_p95_subcarrier", "evm_equalized_coverage",
)
FLOOR = 1e-15


def _db(rms):
    return float(20*math.log10(max(rms, FLOOR)))


@dataclass(frozen=True)
class SymbolEVM:
    rms: float
    peak: float
    percentile95: float

    @property
    def percent(self):
        return 100*self.rms

    @property
    def db(self):
        return _db(self.rms)


def measure_evm(received, reference):
    """Reference-normalized EVM for already aligned/equalized complex symbols."""
    y, x = np.asarray(received, complex), np.asarray(reference, complex)
    if y.shape != x.shape or x.ndim == 0 or not x.size:
        raise ValueError("expected nonempty matching symbol arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite symbol")
    power = float(np.mean(abs(x)**2))
    if not math.isfinite(power) or power <= 0:
        raise ValueError("invalid reference power")
    error = abs(y-x)/np.sqrt(power)
    if not np.isfinite(error).all():
        raise ValueError("nonfinite error vector")
    rms = float(np.sqrt(np.mean(error**2)))
    if not math.isfinite(rms):
        raise ValueError("nonfinite EVM")
    return SymbolEVM(rms, float(np.max(error)), float(np.percentile(error, 95)))


@dataclass(frozen=True)
class ProbeEVM:
    available: bool
    rms: float | None = None
    equalized_rms: float | None = None
    equalized_p95_subcarrier: float | None = None
    equalized_coverage: float = 0.
    bins: tuple = ()
    subcarrier_rms: tuple = ()

    @property
    def percent(self):
        return None if self.rms is None else 100*self.rms

    @property
    def db(self):
        return None if self.rms is None else _db(self.rms)

    def features(self):
        return dict(evm_available=float(self.available),
                    evm_rms=0. if self.rms is None else self.rms,
                    evm_equalized_available=float(self.equalized_rms is not None),
                    evm_equalized_rms=0. if self.equalized_rms is None else self.equalized_rms,
                    evm_equalized_p95_subcarrier=0. if self.equalized_p95_subcarrier is None else self.equalized_p95_subcarrier,
                    evm_equalized_coverage=self.equalized_coverage)


def estimate_probe_evm(samples, sample_rate=4e6, fft_size=64, cp_length=16,
                       training_blocks=4, threshold=.8, min_gain_ratio=.1):
    """Evaluate known unit-symbol training on held-out blocks, not fit residual.

    The channel is fitted using the opposite parity of training blocks.
    Aggregate received-domain EVM weights strong carriers by predicted energy.
    Equalized EVM excludes deep fades below the relative gain threshold and
    reports coverage, avoiding unstable division without hiding missing bins.
    """
    y = np.asarray(samples, dtype=np.complex128)
    if y.ndim != 1 or y.size < 64 or not np.isfinite(y).all():
        raise ValueError("expected at least 64 finite IQ samples")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("invalid sample rate")
    if not math.isfinite(min_gain_ratio) or not 0 < min_gain_ratio <= 1:
        raise ValueError("invalid minimum relative gain")
    reference = probe_waveform(fft_size, cp_length, training_blocks)
    sync = AutomaticSync(fft_size, cp_length, sample_rate, threshold)
    detections = [d for d in sync.detect(y) if d.index+len(reference) <= len(y)]
    if not detections:
        return ProbeEVM(False)
    selected = max(detections, key=lambda d: d.score)
    corrected = sync.correct(y, selected)[:len(reference)]
    width = fft_size+cp_length
    blocks = corrected.reshape(1+training_blocks,width)[1:,cp_length:]
    # Receiver-observable refinement over repeated training. This common
    # synchronization estimate uses all blocks, but channel fit/evaluation
    # use disjoint blocks.
    rotation = np.vdot(blocks[:-1],blocks[1:])
    fine = float(np.angle(rotation)*sample_rate/(2*np.pi*width))
    corrected = corrected*np.exp(-2j*np.pi*fine*np.arange(len(corrected))/sample_rate)
    blocks = corrected.reshape(1+training_blocks,width)[1:,cp_length:]
    tx = AdvancedOFDMTransmitter(fft_size,cp_length)
    bins = np.sort(np.r_[tx.data_bins,tx.pilot_bins])
    observed = tx.ofdm.demodulate(blocks)[:,bins % fft_size]
    delays = np.arange(cp_length+1)
    basis = np.exp(-2j*np.pi*bins[:,None]*delays[None,:]/fft_size)
    error_energy = reference_energy = eq_error = 0.
    eq_count = 0
    perbin_error = np.zeros(len(bins))
    perbin_count = np.zeros(len(bins),dtype=int)
    for parity in (0,1):
        fit = observed[parity::2]
        held = observed[1-parity::2]
        taps = np.linalg.lstsq(basis,fit.mean(axis=0),rcond=None)[0]
        h = basis@taps
        gain_rms = float(np.sqrt(np.mean(abs(h)**2)))
        if not math.isfinite(gain_rms) or gain_rms <= FLOOR:
            return ProbeEVM(False)
        residual = held-h
        error_energy += float(np.sum(abs(residual)**2))
        reference_energy += float(len(held)*np.sum(abs(h)**2))
        valid = abs(h) >= max(FLOOR,min_gain_ratio*gain_rms)
        if np.any(valid):
            equalized_error = abs(held[:,valid]/h[valid]-1)**2
            totals = equalized_error.sum(axis=0)
            eq_error += float(totals.sum())
            eq_count += int(equalized_error.size)
            perbin_error[valid] += totals
            perbin_count[valid] += len(held)
    if reference_energy <= FLOOR**2 or not math.isfinite(reference_energy) or not math.isfinite(error_energy):
        return ProbeEVM(False)
    rms = float(np.sqrt(error_energy/reference_energy))
    measured = perbin_count>0
    perbin = np.sqrt(np.divide(perbin_error,perbin_count,
                               out=np.zeros_like(perbin_error),where=measured))
    eq = float(np.sqrt(eq_error/eq_count)) if eq_count else None
    p95 = float(np.percentile(perbin[measured],95)) if eq_count else None
    coverage = eq_count/observed.size
    report = ProbeEVM(True,rms,eq,p95,coverage,
                      tuple(int(b) for b in bins),
                      tuple(float(v) if valid else None for v,valid in zip(perbin,measured)))
    if not np.isfinite(evm_vector(report.features())).all():
        raise ValueError("nonfinite EVM estimate")
    return report


def evm_vector(features):
    x = np.asarray([features[name] for name in EVM_FIELDS],dtype=np.float64)
    if x.shape != (len(EVM_FIELDS),) or not np.isfinite(x).all():
        raise ValueError("invalid EVM feature vector")
    return x


def write_evm_dataset(input_csv,output_csv,source_commit):
    """Export one observation per Phase 8.2 group using the Phase 8.3 probe."""
    source,output = Path(input_csv),Path(output_csv)
    if source.resolve()==output.resolve() or output.suffix.lower()!=".csv":
        raise ValueError("choose a different CSV output")
    if not isinstance(source_commit,str) or not source_commit.strip():
        raise ValueError("source commit required")
    sidecar=output.with_suffix(".manifest.json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("EVM dataset already exists")
    input_hash=_sha256(source)
    manifest=source.with_suffix(".manifest.json")
    provenance=json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    if provenance is not None and provenance.get("sha256")!=input_hash:
        raise ValueError("input dataset hash mismatch")
    seen={}
    counts=dict(train=0,validation=0,test=0)
    available=equalized=rows=0
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        csv_tmp,json_tmp=Path(tmp)/"evm.csv",Path(tmp)/"manifest.json"
        with source.open(newline="",encoding="utf-8") as f,csv_tmp.open("w",newline="",encoding="utf-8") as out:
            reader=csv.DictReader(f)
            writer=csv.DictWriter(out,fieldnames=("group_id","split")+EVM_FIELDS)
            writer.writeheader()
            for row in reader:
                rows+=1
                group=group_from_row(row)
                if group.split not in counts:
                    raise ValueError("invalid group split")
                if group.group_id in seen:
                    if seen[group.group_id]!=group:
                        raise ValueError("conflicting metadata within group")
                    continue
                seen[group.group_id]=group
                estimate=estimate_probe_evm(simulate_probe(group),group.channel.sample_rate)
                writer.writerow(dict(group_id=group.group_id,split=group.split,**estimate.features()))
                available+=int(estimate.available)
                equalized+=int(estimate.equalized_rms is not None)
                counts[group.split]+=1
        if not seen:
            raise ValueError("input dataset contains no groups")
        if provenance is not None and (provenance.get("rows")!=rows or provenance.get("groups")!=len(seen)):
            raise ValueError("input manifest counts do not match dataset")
        metadata=dict(schema_version=1,source="simulation",source_commit=source_commit,
                      input_sha256=input_hash,input_source_commit=provenance.get("source_commit") if provenance else None,
                      sha256=_sha256(csv_tmp),groups=len(seen),input_rows=rows,split_rows=counts,
                      available_groups=available,equalized_groups=equalized,feature_names=list(EVM_FIELDS),
                      identity_fields=["group_id","split"],numpy=np.__version__,
                      probe=dict(fft_size=64,cp_length=16,training_blocks=4,guard_samples=16,threshold=.8,
                                 min_gain_ratio=.1,channel_fit="opposite parity training blocks"))
        json_tmp.write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists() or sidecar.exists():
            raise FileExistsError("output appeared during estimation")
        csv_tmp.replace(output)
        json_tmp.replace(sidecar)
    return metadata


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args(argv)
    repo=Path(__file__).resolve().parents[3]
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--","src"],cwd=repo,text=True).strip():
        raise RuntimeError("commit or restore source changes before estimation")
    print(json.dumps(write_evm_dataset(args.input,args.output,commit),indent=2))


if __name__=="__main__":
    main()
