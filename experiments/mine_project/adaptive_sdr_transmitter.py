"""Laptop 1 - AI-selected IQ stream builder (OFFLINE, never transmits RF).

Pipeline:  prepared Format A packets  +  channel SNR  ->  AI/guard decision
           -> natural-binary modulation -> [pilot | packets] symbol stream
           -> transmitter/adaptive_selected_symbols.c64 + manifest JSON.

The live/dry-run GNU Radio script (adaptive_sdr_transmitter_live.py) reads
EXACTLY this stream, after verifying it against the manifest (size, SHA-256,
sps, pilot).  Layout of the stream: see pilot_spec.py.

SNR sources - explicit, never guessed:
  --snr-mode receiver    real feedback from Laptop 2 (channel_feedback.json,
                         measurement_source == "usrp_receiver_pilots", fresh,
                         same pilot spec).  Anything else is rejected.
  --snr-mode simulated   OFFLINE TEST ONLY.  Either
                           --sim-noise-voltage V  (GNU Radio AWGN pilot test) or
                           --sim-snr-db X --sim-noise-power P
                         The manifest is labelled SIMULATED_OFFLINE.

Examples (PowerShell, radioconda python):
  python transmitter\\transmitter_packet.py --input "C:\\path\\file.jpg"
  python adaptive_sdr_transmitter.py --snr-mode simulated --sim-noise-voltage 0.2
  python adaptive_sdr_transmitter.py --snr-mode receiver
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.append(str(BASE / "transmitter"))   # appended so transmitter/adaptive_sdr_transmitter.py (shim, same name) never shadows this file

import pilot_spec as spec                                    # noqa: E402
from transmitter_modulation import MODS, bytes_to_symbols    # noqa: E402

NO_RELIABLE = "NO_RELIABLE_MODULATION"
STREAM_NAME = "adaptive_selected_symbols.c64"
INFO_NAME = "adaptive_transmission_info.json"
RECEIVER_SOURCE_LABEL = "usrp_receiver_pilots"
SIMULATED_SOURCE_LABEL = "simulated_awgn_pilots"
LEGACY_SOURCE_LABEL = "received_bpsk_pilots"
MANIFEST_VERSION = 2


class TxError(RuntimeError):
    """A clear, user-facing preparation failure. No transmission is prepared."""


# --------------------------------------------------------------- channel input
def load_receiver_feedback(path, max_age_s=300.0, now=None):
    """Validate real receiver feedback. Returns dict; raises TxError otherwise."""
    path = Path(path)
    if not path.is_file():
        raise TxError(
            f"No receiver feedback file: {path}\n"
            "  Real adaptive operation needs Laptop 2 to run\n"
            "  estimate_gnuradio_snr.py --source usrp on captured pilots.\n"
            "  For software-only testing use:  --snr-mode simulated ...")
    try:
        fb = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as error:
        raise TxError(f"Feedback file is not valid JSON: {error}")
    if not isinstance(fb, dict):
        raise TxError("Feedback file must contain a JSON object.")

    need = ["estimated_snr_db", "estimated_noise_power",
            "measurement_time_utc", "measurement_source"]
    missing = [k for k in need if k not in fb]
    if missing:
        raise TxError(f"Feedback is missing fields: {missing}")

    source = fb["measurement_source"]
    if source == SIMULATED_SOURCE_LABEL:
        raise TxError("Feedback is labelled SIMULATED. It cannot be used as real "
                      "receiver feedback. Use --snr-mode simulated for offline tests.")
    if source == LEGACY_SOURCE_LABEL:
        raise TxError(
            "Feedback uses the legacy label 'received_bpsk_pilots'. Files with "
            "that label were produced by the GNU Radio AWGN simulation, so it "
            "does not prove a real receiver measurement. Re-run the fixed "
            "estimate_gnuradio_snr.py --source usrp on real captured pilots, "
            "or use --snr-mode simulated.")
    if source != RECEIVER_SOURCE_LABEL:
        raise TxError(f"Unknown measurement_source {source!r}; expected "
                      f"{RECEIVER_SOURCE_LABEL!r}.")
    if fb.get("pilot_id") != spec.PILOT_ID:
        raise TxError(f"Feedback pilot_id {fb.get('pilot_id')!r} does not match "
                      f"the transmitter pilot {spec.PILOT_ID!r}.")

    try:
        stamp = datetime.fromisoformat(str(fb["measurement_time_utc"]))
    except ValueError:
        raise TxError("Feedback timestamp is not valid ISO-8601.")
    if stamp.tzinfo is None:
        raise TxError("Feedback timestamp has no timezone.")
    now = now or datetime.now(timezone.utc)
    age = (now - stamp).total_seconds()
    if age < -30:
        raise TxError(f"Feedback timestamp is {-age:.0f} s in the future (clock error?).")
    if age > max_age_s:
        raise TxError(f"Receiver feedback is stale: {age:.0f} s old "
                      f"(limit {max_age_s:.0f} s). Run the estimator again.")

    try:
        snr = float(fb["estimated_snr_db"])
        noise = float(fb["estimated_noise_power"])
    except (TypeError, ValueError):
        raise TxError("SNR / noise power are not numbers.")
    if not np.isfinite(snr):
        raise TxError("Invalid SNR (not finite).")
    if not np.isfinite(noise) or noise <= 0:
        raise TxError("Invalid noise power (must be finite and > 0).")
    return {"snr_db": snr, "noise_power": noise,
            "provenance": "RECEIVER_MEASURED", "real_receiver_feedback": True,
            "measurement_time_utc": stamp.isoformat(),
            "feedback_age_s": round(age, 1),
            "detail": f"{path.name} ({source})"}


def simulated_channel(noise_voltage=None, snr_db=None, noise_power=None, seed=42):
    """OFFLINE simulated channel estimate, clearly labelled SIMULATED."""
    if noise_voltage is not None:
        if snr_db is not None or noise_power is not None:
            raise TxError("Use either --sim-noise-voltage OR --sim-snr-db/--sim-noise-power.")
        if not (np.isfinite(noise_voltage) and 0 <= noise_voltage <= 0.5):
            raise TxError("--sim-noise-voltage must be within 0..0.5")
        try:
            from adaptive_gnuradio_runner import snr_test
        except ImportError as error:
            raise TxError("GNU Radio is required for --sim-noise-voltage. Run with "
                          f"radioconda python, or give --sim-snr-db and "
                          f"--sim-noise-power instead. ({error})")
        snr_db, noise_power = snr_test(noise_voltage, seed)
        detail = f"GNU Radio AWGN pilot test, noise voltage {noise_voltage}, seed {seed}"
    else:
        if snr_db is None or noise_power is None:
            raise TxError("Simulated mode needs --sim-noise-voltage, or both "
                          "--sim-snr-db and --sim-noise-power.")
        detail = "values typed on the command line"
    snr_db, noise_power = float(snr_db), float(noise_power)
    if not np.isfinite(snr_db):
        raise TxError("Invalid simulated SNR (not finite).")
    if not np.isfinite(noise_power) or noise_power <= 0:
        raise TxError("Invalid simulated noise power (must be finite and > 0).")
    return {"snr_db": snr_db, "noise_power": noise_power,
            "provenance": "SIMULATED_OFFLINE", "real_receiver_feedback": False,
            "measurement_time_utc": datetime.now(timezone.utc).isoformat(),
            "feedback_age_s": 0.0, "detail": detail}


# --------------------------------------------------------------- packets
def _parse_packet(raw, expected_id):
    """Check Format A structure + CRC of one prepared packet; return payload."""
    g, pre, hl = spec.GUARD_LEN, len(spec.PREAMBLE), spec.HEADER_LEN
    if len(raw) < g + pre + hl + g + 1:
        raise TxError(f"packet {expected_id}: too short ({len(raw)} bytes)")
    if raw[:g] != bytes([spec.GUARD_BYTE]) * g or raw[-g:] != bytes([spec.GUARD_BYTE]) * g:
        raise TxError(f"packet {expected_id}: guard bytes damaged")
    if raw[g:g + pre] != spec.PREAMBLE:
        raise TxError(f"packet {expected_id}: preamble mismatch")
    head = raw[g + pre:g + pre + hl]
    pid = int.from_bytes(head[:4], "big")
    length = int.from_bytes(head[4:6], "big")
    crc = int.from_bytes(head[6:10], "big")
    payload = raw[g + pre + hl:-g]
    if pid != expected_id:
        raise TxError(f"packet file {expected_id} contains id {pid}")
    if length != len(payload) or not 1 <= length <= spec.MAX_PAYLOAD:
        raise TxError(f"packet {expected_id}: bad payload length field")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise TxError(f"packet {expected_id}: CRC32 mismatch in prepared file")
    return payload


def load_packet_metadata(packet_dir):
    packet_dir = Path(packet_dir)
    meta_file = packet_dir / "metadata.json"
    if not meta_file.is_file():
        raise TxError(f"No metadata.json in {packet_dir}. Run transmitter_packet.py first.")
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as error:
        raise TxError(f"metadata.json is not valid JSON: {error}")
    for key, kind in (("filename", str), ("file_size", int), ("packet_size", int),
                      ("total_packets", int), ("sha256", str)):
        if not isinstance(meta, dict) or not isinstance(meta.get(key), kind):
            raise TxError(f"metadata.json: field {key!r} missing or wrong type")
    if meta["file_size"] <= 0 or meta["total_packets"] <= 0:
        raise TxError("metadata.json describes an empty transmission")
    if len(meta["sha256"]) != 64:
        raise TxError("metadata.json: sha256 is not 64 hex characters")
    expected = (meta["file_size"] + meta["packet_size"] - 1) // meta["packet_size"]
    if expected != meta["total_packets"]:
        raise TxError("metadata.json: total_packets inconsistent with file_size/packet_size")
    files = sorted(packet_dir.glob("packet_*.bin"))
    names = [f"packet_{i:06d}.bin" for i in range(meta["total_packets"])]
    if [f.name for f in files] != names:
        raise TxError(f"Packet files do not match metadata ({len(files)} found, "
                      f"{meta['total_packets']} expected). Stale or missing packets - "
                      "re-run transmitter_packet.py.")
    return meta, files


# --------------------------------------------------------------- stream
def build_stream(packet_dir, modulation, tx_dir, save_per_packet=False):
    """Write pilot + modulated packets. Returns the layout/statistics dict."""
    if modulation not in MODS:
        raise TxError(f"Unsupported modulation: {modulation!r}")
    tx_dir = Path(tx_dir)
    meta, files = load_packet_metadata(packet_dir)
    stream_path = tx_dir / STREAM_NAME
    tmp_path = tx_dir / (STREAM_NAME + ".tmp")
    per_dir = tx_dir / "modulated_packets" / modulation
    if save_per_packet:
        per_dir.mkdir(parents=True, exist_ok=True)

    file_hash = hashlib.sha256()
    stream_hash = hashlib.sha256()
    total_symbols = 0
    sizes = []
    pilot = spec.pilot_symbols()
    try:
        with tmp_path.open("wb") as out:
            raw = pilot.tobytes()
            out.write(raw)
            stream_hash.update(raw)
            total_symbols += len(pilot)
            for i, pf in enumerate(files):
                packet = pf.read_bytes()
                file_hash.update(_parse_packet(packet, i))
                syms = bytes_to_symbols(packet, modulation)
                raw = syms.tobytes()
                out.write(raw)
                stream_hash.update(raw)
                total_symbols += len(syms)
                sizes.append((len(packet), len(syms)))
                if save_per_packet:
                    syms.tofile(per_dir / f"{pf.stem}.c64")
        if file_hash.hexdigest() != meta["sha256"]:
            raise TxError("Packet payloads do not reassemble to the SHA-256 in "
                          "metadata.json (stale or corrupt prepared packets).")
        os.replace(tmp_path, stream_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    k = MODS[modulation]
    full_bytes, full_syms = sizes[0]
    last_bytes, last_syms = sizes[-1]
    if any(s != sizes[0] for s in sizes[:-1]):
        raise TxError("Internal error: non-final packets differ in size")
    return {
        "metadata": meta,
        "stream_path": stream_path,
        "stream_symbols": total_symbols,
        "stream_sha256": stream_hash.hexdigest(),
        "packets": len(files),
        "full_packet_bytes": full_bytes, "full_packet_symbols": full_syms,
        "last_packet_bytes": last_bytes, "last_packet_symbols": last_syms,
        "padding_bits_full_packet": full_syms * k - 8 * full_bytes,
        "padding_bits_last_packet": last_syms * k - 8 * last_bytes,
    }


def write_manifest(tx_dir, modulation, channel, ai, layout):
    """Write the manifest that the live transmitter validates against."""
    k = MODS[modulation]
    meta = layout["metadata"]
    n_sym = layout["stream_symbols"]
    info = {
        "manifest_version": MANIFEST_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rf_transmission_enabled": False,
        "note": "Offline preparation only. RF is started solely by "
                "adaptive_sdr_transmitter_live.py --transmit-rf.",
        "modulation": modulation,
        "bits_per_symbol": k,
        "mapping": "natural-binary (transmitter_modulation.points_for), MSB first",
        "estimated_snr_db": channel["snr_db"],
        "estimated_noise_power": channel["noise_power"],
        "channel_estimate": {
            "provenance": channel["provenance"],
            "real_receiver_feedback": channel["real_receiver_feedback"],
            "measurement_time_utc": channel["measurement_time_utc"],
            "feedback_age_s_at_preparation": channel["feedback_age_s"],
            "detail": channel["detail"],
        },
        "adaptive_live_channel_estimation": bool(channel["real_receiver_feedback"]),
        "ai": ai,
        "samples_per_symbol": spec.SPS,
        "sample_rate_hz": spec.SAMPLE_RATE,
        "symbol_rate_hz": spec.SYMBOL_RATE,
        "rrc": {"alpha": spec.RRC_ALPHA, "span_symbols": spec.RRC_SPAN_SYMBOLS,
                "ntaps": spec.RRC_NTAPS},
        "center_freq_hz_default": spec.CENTER_FREQ_HZ,
        "stream_file": STREAM_NAME,
        "stream_file_note": "relative to this manifest's folder",
        "stream_format": "complex64 little-endian, 1 sample = 1 symbol, pre-pulse-shaping",
        "stream_symbols": n_sym,
        "stream_bytes": n_sym * 8,
        "stream_sha256": layout["stream_sha256"],
        "expected_pulse_shaped_samples": n_sym * spec.SPS,
        "pilot": spec.pilot_description(),
        "data": {
            "start_symbol": spec.PILOT_SYMBOLS,
            "start_sample_after_interpolation": spec.PILOT_SYMBOLS * spec.SPS,
            "symbols": n_sym - spec.PILOT_SYMBOLS,
            "padding": "zero bits appended to the end of EACH packet to a "
                       "multiple of bits_per_symbol (matters for 8PSK, 64QAM)",
        },
        "packet_format": {
            "id": spec.PACKET_FORMAT_ID,
            "layout": "32xA5 | preamble16 | id4 len2 crc32(payload)4 (big-endian) | payload<=1024 | 32xA5",
            "preamble_hex": spec.PREAMBLE.hex().upper(),
            "packets": layout["packets"],
            "full_packet_bytes": layout["full_packet_bytes"],
            "full_packet_symbols": layout["full_packet_symbols"],
            "last_packet_bytes": layout["last_packet_bytes"],
            "last_packet_symbols": layout["last_packet_symbols"],
            "padding_bits_full_packet": layout["padding_bits_full_packet"],
            "padding_bits_last_packet": layout["padding_bits_last_packet"],
            "packet_k_start_symbol": f"{spec.PILOT_SYMBOLS} + k*full_packet_symbols",
        },
        "source_file": {"name": meta["filename"], "bytes": meta["file_size"],
                        "sha256": meta["sha256"]},
        "sha256_and_packet_count_are_in_band": False,
        "sha256_note": "File SHA-256 and total packet count are NOT transmitted in-band "
                       "(Format A has no file header); the receiver needs metadata.json.",
        # kept for older tools
        "packets": layout["packets"],
        "symbols": n_sym,
        "stream_file_abs": str(layout["stream_path"]),
    }
    path = Path(tx_dir) / INFO_NAME
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=4), encoding="utf-8")
    os.replace(tmp, path)
    return info


def invalidate_outputs(tx_dir):
    """Remove the previous stream/manifest/shaped file (generated artefacts only).

    A failed preparation must never leave an old stream that the live
    transmitter could pick up.  Returns the number of files removed."""
    tx_dir = Path(tx_dir)
    removed = 0
    for stale in (tx_dir / STREAM_NAME, tx_dir / INFO_NAME,
                  tx_dir / (STREAM_NAME + ".tmp"), tx_dir / "adaptive_pulse_shaped.c64"):
        if stale.exists():
            stale.unlink()
            removed += 1
    return removed


def prepare_transmission(channel, tx_dir, packet_dir, selector=None, save_per_packet=False):
    """Run AI selection and build the stream. `selector` is for tests only;
    the CLI always uses the real AdaptiveAISelector."""
    tx_dir = Path(tx_dir)
    invalidate_outputs(tx_dir)
    load_packet_metadata(packet_dir)          # fail early, before the AI runs

    if selector is None:
        from adaptive_ai_selector import AdaptiveAISelector
        try:
            selector = AdaptiveAISelector()
        except (FileNotFoundError, ValueError) as error:
            raise TxError("AI model or dataset unavailable: "
                          f"{error}\n  Required next to ai_reliability_guard.py: "
                          "adaptive_modulation_model_best_50000.pkl and "
                          "adaptive_training_dataset_50000.csv. "
                          "No fallback modulation is used.")
    modulation = selector.select(channel["snr_db"], channel["noise_power"])
    if modulation == NO_RELIABLE:
        raise TxError("AI/guard rejected the channel conditions "
                      "(NO_RELIABLE_MODULATION). No transmission prepared.")
    if modulation not in MODS:
        raise TxError(f"AI returned unsupported modulation {modulation!r}")

    layout = build_stream(packet_dir, modulation, tx_dir, save_per_packet)
    ai = {"selector": type(selector).__name__, "selected_modulation": modulation}
    info = write_manifest(tx_dir, modulation, channel, ai, layout)
    return modulation, info


def main(argv=None):
    p = argparse.ArgumentParser(description="AI-selected IQ stream builder (no RF)")
    p.add_argument("--snr-mode", choices=["receiver", "simulated"], required=True,
                   help="receiver = real Laptop 2 feedback; simulated = offline test")
    p.add_argument("--feedback", type=Path, default=BASE / "channel_feedback.json")
    p.add_argument("--max-feedback-age-s", type=float, default=300.0)
    p.add_argument("--sim-noise-voltage", type=float)
    p.add_argument("--sim-snr-db", type=float)
    p.add_argument("--sim-noise-power", type=float)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tx-dir", type=Path, default=BASE / "transmitter")
    p.add_argument("--packet-dir", type=Path, default=None)
    p.add_argument("--save-per-packet", action="store_true",
                   help="also write modulated_packets/<MOD>/packet_*.c64")
    a = p.parse_args(argv)
    packet_dir = a.packet_dir or (a.tx_dir / "prepared_packets")

    print("=" * 60)
    print("ADAPTIVE SDR - AI IQ STREAM BUILDER (offline, no RF)")
    print("=" * 60)
    try:
        a.tx_dir.mkdir(parents=True, exist_ok=True)
        if invalidate_outputs(a.tx_dir):
            print("Previous stream/manifest removed (never reused after a new request).")
        if a.snr_mode == "receiver":
            channel = load_receiver_feedback(a.feedback, a.max_feedback_age_s)
        else:
            channel = simulated_channel(a.sim_noise_voltage, a.sim_snr_db,
                                        a.sim_noise_power, a.seed)
            print("*** SIMULATED CHANNEL - NOT a real receiver measurement ***")
        print(f"SNR: {channel['snr_db']:.2f} dB | noise power: {channel['noise_power']:.6f}"
              f" | provenance: {channel['provenance']}")
        modulation, info = prepare_transmission(channel, a.tx_dir, packet_dir,
                                                save_per_packet=a.save_per_packet)
    except TxError as error:
        print("\nTRANSMITTER PREPARATION STOPPED\nReason:", error)
        return 1

    print("\n===== STREAM READY =====")
    print("Modulation      :", modulation)
    print("Packets         :", info["packets"])
    print("Pilot symbols   :", spec.PILOT_SYMBOLS, f"({spec.PILOT_ID})")
    print("Total symbols   :", info["stream_symbols"])
    print("Stream          :", info["stream_file_abs"])
    print("Stream SHA-256  :", info["stream_sha256"])
    print("Channel source  :", info["channel_estimate"]["provenance"])
    print("Live adaptive channel estimation:",
          "YES (receiver feedback)" if info["adaptive_live_channel_estimation"]
          else "NO (simulated/offline)")
    print("RF transmission : DISABLED (this script never transmits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
