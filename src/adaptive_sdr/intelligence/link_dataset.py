"""Streaming synthetic packet-level datasets for PHY/ACM research.

Ground truth is the result of the Phase 7 OFDM receiver, not an SNR rule.
The simulator knows channel/noise settings; they are not receiver features.
"""
import argparse
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.phy.advanced_frame import MAX_PAYLOAD
from adaptive_sdr.phy.backend_transceiver import BackendReceiver, BackendTransmitter
from adaptive_sdr.phy.bit_pipeline import BitPipeline
from adaptive_sdr.phy.transceiver_config import MODULATIONS, CODINGS


# Fixed reference conditions, not a claim to model every real RF channel.
SCENARIOS = {
    "awgn": {},
    "multipath": {"taps": (1+0j, .35+.2j, -.15+.1j), "delays": (0, 3, 9)},
    "rayleigh": {"fading": "rayleigh", "doppler_hz": 80.},
    "rician": {"fading": "rician", "rician_k": 4., "doppler_hz": 80.},
    "cfo": {"cfo_hz": 1800.},
    "doppler": {"fading": "rician", "doppler_hz": 500.},
    "interference": {"interference_db": -12., "interference_hz": 100000.},
    "combined": {"fading": "rician", "taps": (1+0j, .3+.1j),
                 "delays": (0, 5), "cfo_hz": 1500., "doppler_hz": 150.,
                 "interference_db": -18.},
}
FIELDS = (
    "group_id", "split", "source", "scenario", "repeat", "master_seed",
    "payload_seed", "channel_seed", "payload_bytes", "payload_sha256",
    "snr_db", "sample_rate", "channel_parameters", "backend", "modulation",
    "coding", "information_bits", "coded_bits", "code_rate", "tx_samples",
    "rx_samples", "noise_variance_oracle", "packet_success", "packet_error",
    "offered_bps", "goodput_bps", "processing_seconds",
)


@dataclass(frozen=True)
class DatasetConfig:
    snr_values: tuple = tuple(range(-5, 46, 5))
    scenarios: tuple = tuple(SCENARIOS)
    modulations: tuple = tuple(MODULATIONS)
    codings: tuple = tuple(sorted(CODINGS))
    payload_sizes: tuple = (32,)
    repeats: int = 10
    seed: int = 42
    sample_rate: float = 4e6
    backend: str = "cpu"

    def __post_init__(self):
        for attr in ("snr_values", "scenarios", "modulations", "codings", "payload_sizes"):
            values = tuple(getattr(self, attr))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{attr} must be nonempty and unique")
            object.__setattr__(self, attr, values)
        if any(not math.isfinite(v) or not -60 <= v <= 100 for v in self.snr_values):
            raise ValueError("SNR sweep must contain finite values between -60 and 100 dB")
        if any(s not in SCENARIOS for s in self.scenarios):
            raise ValueError("unknown scenario")
        if any(m not in MODULATIONS for m in self.modulations) or any(c not in CODINGS for c in self.codings):
            raise ValueError("unknown integrated PHY profile")
        if any(type(n) is not int or not 1 <= n <= MAX_PAYLOAD for n in self.payload_sizes):
            raise ValueError("invalid payload size")
        if type(self.repeats) is not int or self.repeats < 1 or type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid repeats or seed")
        if not math.isfinite(self.sample_rate) or self.sample_rate <= 0 or self.backend not in ("cpu", "cuda"):
            raise ValueError("invalid sample rate or backend")

    @property
    def group_count(self):
        return len(self.snr_values)*len(self.scenarios)*len(self.payload_sizes)*self.repeats

    @property
    def row_count(self):
        return self.group_count*len(self.modulations)*len(self.codings)


@dataclass(frozen=True)
class TrialGroup:
    group_id: str
    split: str
    scenario: str
    repeat: int
    master_seed: int
    payload_seed: int
    payload_bytes: int
    channel: WirelessChannel


def _digest(*values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode("utf-8")).digest()


def groups(config):
    """Same group for all PHY profiles; stable across profile subset/order changes."""
    for scenario, snr, size, repeat in itertools.product(
            config.scenarios, config.snr_values, config.payload_sizes, range(config.repeats)):
        key = (config.seed, scenario, float(snr), size, repeat, float(config.sample_rate))
        digest = _digest("group-v1", *key)
        group_id = digest.hex()
        # Assign once for the realization, not once per candidate profile.
        split_number = int.from_bytes(_digest("split-v1", *key)[:8], "big") % 100
        split = "train" if split_number < 70 else "validation" if split_number < 85 else "test"
        payload_seed = int.from_bytes(_digest("payload-v1", *key)[:8], "big")
        channel_seed = int.from_bytes(_digest("channel-v1", *key)[:8], "big")
        channel = WirelessChannel(sample_rate=config.sample_rate, snr_db=float(snr),
                                  seed=channel_seed, **SCENARIOS[scenario])
        yield TrialGroup(group_id, split, scenario, repeat, config.seed, payload_seed, size, channel)


def _channel_json(channel):
    params = asdict(channel)
    params["taps"] = [[float(complex(t).real), float(complex(t).imag)] for t in channel.taps]
    return json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False)


def group_from_row(row):
    """Reconstruct a simulation group from a generated row (including CSV strings)."""
    params = json.loads(row["channel_parameters"])
    params["taps"] = tuple(complex(*t) for t in params["taps"])
    params["delays"] = tuple(params["delays"])
    channel = WirelessChannel(**params)
    return TrialGroup(row["group_id"], row["split"], row["scenario"], int(row["repeat"]),
                      int(row["master_seed"]), int(row["payload_seed"]),
                      int(row["payload_bytes"]), channel)


def waveforms(group, modulation, coding, backend="cpu"):
    """Regenerate exact inputs and synthetic received IQ for later feature extraction."""
    payload = np.random.default_rng(group.payload_seed).integers(
        0, 256, group.payload_bytes, dtype=np.uint8).tobytes()
    x = BackendTransmitter(backend=backend).encode(payload, modulation, coding, sequence=0).ravel()
    y = group.channel.apply(x)
    clean = replace(group.channel, snr_db=None, interference_db=None).apply(x)
    # Same oracle variance convention as the Phase 7 benchmark.
    variance = max(1e-12, float(np.mean(abs(clean)**2))*10**(-group.channel.snr_db/10))
    return payload, x, y, variance


def evaluate(group, modulation, coding, backend="cpu"):
    start = time.perf_counter()
    payload, x, y, variance = waveforms(group, modulation, coding, backend)
    rx = BackendReceiver(sample_rate=group.channel.sample_rate, backend=backend)
    try:
        frames = rx.receive(y, variance)
    except Exception as exc:
        # Reed-Solomon may report uncorrectable errors outside ValueError.
        # Never turn an unexpected programming or dependency failure into a label.
        if coding != "reed_solomon":
            raise
        from adaptive_sdr.phy.reed_solomon import ReedSolomonError
        if not isinstance(exc, ReedSolomonError):
            raise
        frames = []
    success = int(any(f.header.sequence == 0 and f.header.modulation == modulation and
                      f.header.coding == coding and f.payload == payload for f in frames))
    elapsed = time.perf_counter() - start
    fec = BitPipeline(coding).fec
    offered = len(payload)*8*group.channel.sample_rate/len(x)
    return dict(group_id=group.group_id, split=group.split, source="simulation",
                scenario=group.scenario, repeat=group.repeat, master_seed=group.master_seed,
                payload_seed=group.payload_seed, channel_seed=group.channel.seed,
                payload_bytes=len(payload), payload_sha256=hashlib.sha256(payload).hexdigest(),
                snr_db=group.channel.snr_db, sample_rate=group.channel.sample_rate,
                channel_parameters=_channel_json(group.channel), backend=backend,
                modulation=modulation, coding=coding, information_bits=fec.k,
                coded_bits=fec.n, code_rate=fec.rate, tx_samples=len(x), rx_samples=len(y),
                noise_variance_oracle=variance, packet_success=success, packet_error=1-success,
                offered_bps=offered, goodput_bps=success*offered, processing_seconds=elapsed)


def generate(config):
    """Yield one row per channel realization and integrated modulation/FEC profile."""
    for group in groups(config):
        for mode, coding in itertools.product(config.modulations, config.codings):
            yield evaluate(group, mode, coding, config.backend)


def write_dataset(path, config, source_commit, progress_every=0):
    """Write bounded-memory CSV and provenance sidecar; refuse to overwrite outputs."""
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ValueError("source commit is required")
    if type(progress_every) is not int or progress_every < 0:
        raise ValueError("invalid progress interval")
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("output must be a CSV file")
    manifest = path.with_suffix(".manifest.json")
    if path.exists() or manifest.exists():
        raise FileExistsError("dataset or manifest already exists; choose a new output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(train=0, validation=0, test=0)
    successes = count = 0
    # Temporary files on same filesystem; publish only after the full sweep.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp_csv = Path(folder)/"data.csv"
        temp_manifest = Path(folder)/"manifest.json"
        with temp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for row in generate(config):
                writer.writerow(row)
                count += 1
                successes += row["packet_success"]
                counts[row["split"]] += 1
                if progress_every and count % progress_every == 0:
                    print(f"Dataset rows: {count}/{config.row_count}", flush=True)
        if count != config.row_count:
            raise RuntimeError("incomplete dataset")
        # Hash in bounded memory rather than loading the CSV into RAM.
        digest = hashlib.sha256()
        with temp_csv.open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                digest.update(chunk)
        metadata = {
            "schema_version": 1, "source": "simulation", "source_commit": source_commit,
            "python": platform.python_version(), "numpy": np.__version__,
            "config": asdict(config), "rows": count, "groups": config.group_count,
            "split_rows": counts, "successful_packets": successes, "sha256": digest.hexdigest(),
            "split_method": "deterministic group hash, approximately 70/15/15",
            "snr_definition": "clean channel sample power / additive noise power",
            "receiver_noise_variance": "simulator oracle; not a deployment feature",
            "timing_definition": "host wall time including TX, channel simulation and RX",
            "code_rate_definition": "native FEC information bits / coded bits; excludes frame overhead",
            "goodput_definition": "verified payload bits / transmitted frame duration; no MAC/ARQ overhead",
        }
        if config.backend == "cuda":
            import torch
            metadata["torch"] = torch.__version__
            metadata["cuda"] = torch.version.cuda
        temp_manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        if path.exists() or manifest.exists():
            raise FileExistsError("output appeared during sweep")
        temp_csv.replace(path)
        temp_manifest.replace(manifest)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--snr-db", nargs="+", type=float, default=DatasetConfig.snr_values)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=DatasetConfig.scenarios)
    parser.add_argument("--modulations", nargs="+", choices=MODULATIONS, default=DatasetConfig.modulations)
    parser.add_argument("--codings", nargs="+", choices=sorted(CODINGS), default=DatasetConfig.codings)
    parser.add_argument("--payload-bytes", nargs="+", type=int, default=DatasetConfig.payload_sizes)
    parser.add_argument("--repeats", type=int, default=DatasetConfig.repeats)
    parser.add_argument("--seed", type=int, default=DatasetConfig.seed)
    parser.add_argument("--sample-rate", type=float, default=DatasetConfig.sample_rate)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    config = DatasetConfig(tuple(args.snr_db), tuple(args.scenarios), tuple(args.modulations),
                           tuple(args.codings), tuple(args.payload_bytes), args.repeats, args.seed,
                           args.sample_rate, args.backend)
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=repo, text=True).strip():
        raise RuntimeError("commit or restore source changes before generating a reproducible dataset")
    print(f"Generating {config.row_count} packet trials across {config.group_count} groups", flush=True)
    metadata = write_dataset(args.output, config, commit, progress_every=100)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
