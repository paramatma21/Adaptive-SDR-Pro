"""Phase 8.19: AI-selected OFDM multimedia transfers using measured sounding.

Simulation only: fixed calibrated payload contexts, in-band manifest, local
stop-and-wait ACK/NACK, bounded retries, exact file integrity. No RF or codecs.
"""
import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
from time import perf_counter
import wave
import zlib

import numpy as np

from adaptive_sdr.intelligence.adaptive_rate import ChannelFeedback, IntelligentRateController
from adaptive_sdr.intelligence.channel_features import _sha256, simulate_probe
from adaptive_sdr.intelligence.link_dataset import group_from_row
from adaptive_sdr.phy.backend_transceiver import BackendReceiver

KINDS = {"image": 1, "audio": 2, "video": 3}
NAMES = {n: k for k, n in KINDS.items()}
MANIFEST = struct.Struct("!4sBBQ32s")
MAX_MEDIA_BYTES = 65536
DELAY_S = .005


def _digest(data):
    return hashlib.sha256(data).digest()


def packetize(kind, data, packet_bytes):
    """Send the manifest in-band, even when it spans many PHY packets."""
    if (kind not in KINDS or not isinstance(data, bytes) or not 0 < len(data) <= MAX_MEDIA_BYTES
            or type(packet_bytes) is not int or not 1 <= packet_bytes <= 1048576):
        raise ValueError("invalid media or calibrated packet length")
    body = MANIFEST.pack(b"AMM1", 1, KINDS[kind], len(data), _digest(data)) + data
    body += bytes((-len(body)) % packet_bytes)
    return tuple(body[i:i+packet_bytes] for i in range(0, len(body), packet_bytes))


class MediaAssembler:
    """Receiver-owned contiguous sequence state; never reads the sender's bytes."""

    def __init__(self, packet_bytes):
        if type(packet_bytes) is not int or not 1 <= packet_bytes <= 1048576:
            raise ValueError("invalid calibrated packet length")
        self.packet_bytes = packet_bytes
        self.parts = []
        self.kind = None
        self.length = None
        self.digest = None
        self.expected_packets = None

    def accept(self, sequence, payload):
        """ACK a CRC-validated decoded fragment only if it is the expected sequence."""
        if (type(sequence) is not int or sequence < 0 or not isinstance(payload, bytes)
                or len(payload) != self.packet_bytes):
            return False
        if sequence < len(self.parts):
            return self.parts[sequence] == payload  # idempotent duplicate ACK
        if sequence != len(self.parts) or (self.expected_packets is not None
                and sequence >= self.expected_packets):
            return False
        # Validate the manifest as soon as its final bytes arrive, before ACK.
        if self.length is None and (sequence+1)*self.packet_bytes >= MANIFEST.size:
            head = b"".join(self.parts) + payload
            magic, version, media_id, length, digest = MANIFEST.unpack_from(head)
            if magic != b"AMM1" or version != 1 or media_id not in NAMES or not 0 < length <= MAX_MEDIA_BYTES:
                return False
            self.kind, self.length, self.digest = NAMES[media_id], length, digest
            self.expected_packets = (MANIFEST.size+length+self.packet_bytes-1)//self.packet_bytes
        self.parts.append(payload)
        return True

    def recover(self):
        if self.expected_packets is None or len(self.parts) != self.expected_packets:
            return None
        raw = b"".join(self.parts)
        end = MANIFEST.size+self.length
        data = raw[MANIFEST.size:end]
        if len(data) != self.length or any(raw[end:]) or _digest(data) != self.digest:
            return None
        return self.kind, data


def _png_chunk(name, data):
    return struct.pack("!I", len(data))+name+data+struct.pack("!I", zlib.crc32(name+data)&0xffffffff)


def sample_media():
    """Tiny valid original test media. No external files or additional libraries."""
    raw = bytes(v for y in range(8) for v in (0, *[(x*32+y*16) % 256 for x in range(8)]))
    png = (b"\x89PNG\r\n\x1a\n"
           + _png_chunk(b"IHDR", struct.pack("!IIBBBBB", 8, 8, 8, 0, 0, 0, 0))
           + _png_chunk(b"IDAT", zlib.compress(raw)) + _png_chunk(b"IEND", b""))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        # Non-musical 1 kHz reference tone, 50 ms.
        w.writeframes(bytes(128+int(70*math.sin(2*math.pi*1000*i/8000)) for i in range(400)))
    video = bytearray(b"YUV4MPEG2 W8 H8 F4:1 Ip A1:1 C420jpeg\n")
    for frame in range(4):
        video += b"FRAME\n"
        video += bytes(220 if (x+frame*2)%8 < 2 else 32 for y in range(8) for x in range(8))
        video += bytes([128])*32
    return {"image": (".png", png), "audio": (".wav", buffer.getvalue()),
            "video": (".y4m", bytes(video))}


def held_out_groups(input_csv):
    """Use held-out channel parameters only. Never read candidate outcome labels."""
    result = {}
    with Path(input_csv).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = group_from_row(row)
            if g.split == "test":
                if g.group_id in result and result[g.group_id] != g:
                    raise ValueError("inconsistent held-out group")
                result[g.group_id] = g
    if not result:
        raise ValueError("no held-out channel groups")
    return tuple(result[k] for k in sorted(result))


def choose_context(groups, contexts, packet_bytes=None, sample_rate=None):
    counts = Counter((g.payload_bytes, g.channel.sample_rate) for g in groups)
    candidates = [p for p in contexts if counts[p]
                  and (packet_bytes is None or p[0] == packet_bytes)
                  and (sample_rate is None or p[1] == sample_rate)]
    if not candidates:
        raise ValueError("no matching calibrated held-out packet context")
    # Prefer the context with most held-out groups; 4 MS/s then larger
    # payloads break ties. Never select an untrained length/sample rate.
    return max(candidates, key=lambda p: (counts[p], p[1] == 4e6, p[0], p[1]))


class ReplaySchedule:
    """Cycle all held-out channel parameter groups with fresh deterministic seeds."""

    def __init__(self, groups, seed=42):
        if not groups or type(seed) is not int or seed < 0:
            raise ValueError("invalid replay schedule")
        self.groups = tuple(groups)
        self.seed = seed
        self.index = 0

    def next(self):
        i = self.index
        base = self.groups[i % len(self.groups)]
        self.index += 1
        raw = _digest(f"multimedia-v1:{self.seed}:{i}:{base.group_id}".encode())
        trial = replace(base, group_id=raw.hex(),
                        channel=replace(base.channel, seed=int.from_bytes(raw[:8], "big")))
        return i, base, trial


def _frames(receiver, samples, variance, coding):
    try:
        return receiver.receive(samples, variance)
    except Exception as exc:
        if coding != "reed_solomon":
            raise
        from adaptive_sdr.phy.reed_solomon import ReedSolomonError
        if not isinstance(exc, ReedSolomonError):
            raise
        return ()


def transfer(kind, data, controller, schedule, packet_bytes, sample_rate,
             max_attempts=24, phy_backend="cpu"):
    """One isolated media session. ACK feedback is local simulation bookkeeping."""
    if type(max_attempts) is not int or not 1 <= max_attempts <= 256:
        raise ValueError("invalid retry opportunity limit")
    if (packet_bytes, sample_rate) not in controller.contexts:
        raise ValueError("unsupported calibrated packet context")
    if controller.max_feedback_age < DELAY_S:
        raise ValueError("freshness window below simulated feedback delay")
    if any((g.payload_bytes, g.channel.sample_rate) != (packet_bytes, sample_rate)
           for g in schedule.groups):
        raise ValueError("schedule/sample context mismatch")
    packets = packetize(kind, data, packet_bytes)
    assembler = MediaAssembler(packet_bytes)
    receiver = BackendReceiver(sample_rate=sample_rate, backend=phy_backend)
    records = []
    started = perf_counter()
    for sequence, packet in enumerate(packets):
        ack = False
        for opportunity in range(1, max_attempts+1):
            i, base, trial = schedule.next()
            probe = simulate_probe(trial)
            t = float(i)
            start = perf_counter()
            feedback = ChannelFeedback.from_iq(probe, i, t, sample_rate)
            feature_ms = (perf_counter()-start)*1000
            controller.update_feedback(feedback)
            start = perf_counter()
            plan = controller.select(packet_bytes, sample_rate, t+DELAY_S)
            selection_ms = (perf_counter()-start)*1000
            p = plan.profile
            process_ms = None
            tx_samples = 0
            if p is not None:
                start = perf_counter()
                x = controller._encode_plan(packet, plan, sequence).ravel()
                tx_samples = x.size
                y = trial.channel.apply(x)
                # No sender-byte comparison or oracle noise variance in ACK logic.
                for frame in _frames(receiver, y, feedback.decoder_variance, p.coding):
                    if (frame.header.sequence == sequence
                            and frame.header.payload_length == packet_bytes
                            and assembler.accept(frame.header.sequence, frame.payload)):
                        ack = True
                        break
                process_ms = (perf_counter()-start)*1000
            records.append(dict(media=kind, frame_sequence=sequence, opportunity=opportunity,
                                feedback_sequence=i, source_group=base.group_id, trial_group=trial.group_id,
                                scenario=base.scenario, measured_sinr_db=plan.sinr_db,
                                reason=plan.reason, modulation=p.modulation if p else None,
                                coding=p.coding if p else None, code_rate=p.code_rate if p else None,
                                confidence=plan.probability, offered_bps=plan.offered_bps,
                                expected_goodput_bps=plan.expected_goodput_bps, ack=int(ack),
                                tx_samples=int(tx_samples), probe_samples=int(probe.size),
                                feature_ms=feature_ms, selection_ms=selection_ms, process_ms=process_ms))
            if ack:
                break
        if not ack:
            break  # bounded stop-and-wait; never invent missing bytes.
    recovered = assembler.recover()
    exact = recovered is not None and recovered[0] == kind and recovered[1] == data
    elapsed = perf_counter()-started
    tx = sum(r["tx_samples"] for r in records)
    probe = sum(r["probe_samples"] for r in records)
    sent = [r for r in records if r["tx_samples"]]
    acks = sum(r["ack"] for r in records)
    bits = 8*len(data) if exact else 0
    airtime = tx/sample_rate
    total_airtime = (tx+probe)/sample_rate
    profiles = [r["modulation"]+":"+r["coding"] for r in sent]
    stats = dict(media=kind, source_bytes=len(data), source_sha256=_digest(data).hex(),
                 recovered_sha256=_digest(recovered[1]).hex() if recovered else None,
                 exact_recovery=exact, recovered_bytes=len(recovered[1]) if exact else 0,
                 expected_packets=len(packets), received_packets=len(assembler.parts),
                 sounding_opportunities=len(records), tx_attempts=len(sent), acked_packets=acks,
                 failed_tx_attempts=len(sent)-acks, no_tx_opportunities=len(records)-len(sent),
                 attempted_per=(len(sent)-acks)/len(sent) if sent else None,
                 profile_counts=dict(Counter(profiles)),
                 profile_changes=sum(a != b for a,b in zip(profiles, profiles[1:])),
                 decision_reasons=dict(Counter(r["reason"] for r in records)),
                 tx_samples=tx, probe_samples=probe, data_airtime_s=airtime,
                 probe_inclusive_airtime_s=total_airtime,
                 application_data_goodput_bps=bits/airtime if airtime else 0.,
                 probe_inclusive_goodput_bps=bits/total_airtime if total_airtime else 0.,
                 host_processing_s=elapsed, host_application_bps=bits/elapsed if elapsed else 0.)
    # Receiver integrity comes from its in-band SHA; exact comparison is
    # an independent experiment assertion, never used for packet ACK.
    return recovered[1] if exact else None, stats, records


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_verified(input_csv, comparison, inference, rate_dir):
    """Bind the frozen model and its successful preceding experiment."""
    comparison, inference, rate_dir = map(Path, (comparison, inference, rate_dir))
    cp, ip, rp = (_json(d/"report.json") for d in (comparison, inference, rate_dir))
    data_hash = _sha256(input_csv)
    bundle_hash = _sha256(comparison/"acm_bundle.json")
    comparison_hash = _sha256(comparison/"report.json")
    inference_hash = _sha256(inference/"report.json")
    bundle = _json(comparison/"acm_bundle.json")
    if (cp.get("model_type") != "ai_model_comparison"
            or ip.get("model_type") != "ai_inference_benchmark"
            or rp.get("model_type") != "intelligent_adaptive_rate"
            or any(r.get("input_sha256") != data_hash for r in (cp, ip, rp))
            or any(r.get("acm_bundle_sha256") != bundle_hash for r in (cp, ip, rp))
            or any(r.get("comparison_report_sha256") != comparison_hash for r in (ip, rp))
            or rp.get("inference_report_sha256") != inference_hash
            or ip.get("benchmarks_sha256") != _sha256(inference/"inference_benchmarks.csv")
            or rp.get("decisions_sha256") != _sha256(rate_dir/"decisions.csv")
            or cp["acm"]["selection"] != bundle["selection"]
            or any(r["selected_acm"] != bundle["selection"]["selected"] for r in (ip, rp))
            or rp.get("source") != "simulation" or rp.get("source_split") != "test"):
        raise ValueError("Phase 8.16–8.18 artifact provenance mismatch")
    selected = bundle["selection"]["selected"]
    if selected is None:
        raise ValueError("no validation-eligible model; cannot demonstrate delivery")
    if not any(c["task"] == "acm" and c["model"] == selected and c["device"] == "cpu"
               and c["parity"] == "pass" for c in ip["cases"]):
        raise ValueError("selected model lacks CPU parity")
    cuda_verified = any(c["task"] == "acm" and c["model"] == selected and c["device"] == "cuda"
                        and c["parity"] == "pass" for c in ip["cases"])
    hashes = dict(input_sha256=data_hash, acm_bundle_sha256=bundle_hash,
                  comparison_report_sha256=comparison_hash, inference_report_sha256=inference_hash,
                  adaptive_rate_report_sha256=_sha256(rate_dir/"report.json"))
    return bundle, rp, cuda_verified, hashes


def run_experiment(input_csv, comparison_dir, inference_dir, rate_dir, output_dir, source_commit,
                   media_paths=None, max_attempts=24, packet_bytes=None, sample_rate=None,
                   device="auto", phy_backend="cpu", seed=42):
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError("multimedia output already exists")
    bundle, previous, cuda_verified, hashes = load_verified(
        input_csv, comparison_dir, inference_dir, rate_dir)
    if device == "cuda" and not cuda_verified:
        raise ValueError("selected ACM lacks CUDA parity evidence")
    effective = "cpu" if device == "auto" and not cuda_verified else device
    controller = IntelligentRateController(bundle, previous["max_feedback_age_s"], effective, phy_backend)
    groups = held_out_groups(input_csv)
    size, rate = choose_context(groups, controller.contexts, packet_bytes, sample_rate)
    schedule = ReplaySchedule(tuple(g for g in groups if (g.payload_bytes, g.channel.sample_rate)
                                    == (size, rate)), seed)
    assets = sample_media()
    for kind, path in (media_paths or {}).items():
        if kind not in KINDS:
            raise ValueError("unknown media type")
        p = Path(path)
        if not 0 < p.stat().st_size <= MAX_MEDIA_BYTES:
            raise ValueError("provided media exceeds simulation limit or is empty")
        suffix = p.suffix.lower()
        if not suffix or not suffix[1:].isalnum() or len(suffix) > 10:
            raise ValueError("invalid media file extension")
        assets[kind] = (suffix, p.read_bytes())
    dest.parent.mkdir(parents=True, exist_ok=True)
    report = dict(model_type="ai_adaptive_multimedia", source="simulation", source_commit=source_commit,
                  source_split="test_channel_parameters", selected_acm=controller.model,
                  inference_device=controller.device, phy_backend=phy_backend, packet_bytes=size,
                  sample_rate=rate, held_out_groups=len(schedule.groups), seed=seed,
                  max_opportunities_per_packet=max_attempts, feedback_delay_s=DELAY_S,
                  max_feedback_age_s=controller.max_feedback_age, manifest_bytes=MANIFEST.size,
                  **hashes)
    all_records, metrics = [], []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        for kind, (suffix, data) in assets.items():
            (stage/(kind+"_source"+suffix)).write_bytes(data)
            recovered, stats, records = transfer(kind, data, controller, schedule, size, rate,
                                                  max_attempts, phy_backend)
            if recovered is not None:
                (stage/(kind+"_received"+suffix)).write_bytes(recovered)
            stats["extension"] = suffix
            metrics.append(stats)
            all_records.extend(records)
            print(f"{kind}: {stats['received_packets']}/{stats['expected_packets']} packets; "
                  f"exact recovery={stats['exact_recovery']}", flush=True)
        with (stage/"attempts.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=tuple(all_records[0]))
            writer.writeheader()
            writer.writerows(all_records)
        report.update(media=metrics, all_exact=all(m["exact_recovery"] for m in metrics),
                      attempts_sha256=_sha256(stage/"attempts.csv"))
        (stage/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        if dest.exists():
            raise FileExistsError("multimedia output appeared")
        stage.replace(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "comparison", "inference", "rate-run", "output"):
        parser.add_argument("--"+name, required=True)
    for kind in KINDS:
        parser.add_argument("--"+kind)
    parser.add_argument("--max-attempts", type=int, default=24)
    parser.add_argument("--packet-bytes", type=int)
    parser.add_argument("--sample-rate", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--phy-backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--source-commit")
    args = parser.parse_args(argv)
    commit = args.source_commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report = run_experiment(args.input, args.comparison, args.inference, args.rate_run, args.output,
                            commit, {k:getattr(args,k) for k in KINDS if getattr(args,k)},
                            args.max_attempts, args.packet_bytes, args.sample_rate,
                            args.device, args.phy_backend, args.seed)
    print(json.dumps(report, indent=2))
    if not report["all_exact"]:
        raise SystemExit("Multimedia validation failed: see recorded outages and retry exhaustion")
    print("PHASE 8 END TO END AI ADAPTIVE MULTIMEDIA SIMULATION: PASS")


if __name__ == "__main__":
    main()
