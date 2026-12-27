"""Bidirectional multimedia access-unit transport over simulated OFDM/TDD.

This deterministic software scenario exercises the existing two-node MAC/PHY
stack with synthetic audio/video access-unit payloads plus interactive and
bulk data in both directions. It does not open capture devices, instantiate
native Opus/H.264 codecs, or transmit over USRP hardware.
"""
import hashlib
import struct

from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.integrated_simulation import (
    SimulationConfig,
    SimulationMessage,
    run_simulation,
)


_AUDIO_MAGIC = b"ASAU"
_VIDEO_MAGIC = b"ASVU"


def _unit_payload(magic, sequence, size):
    if len(magic) != 4 or type(sequence) is not int or sequence < 0 or size < 16:
        raise ValueError("invalid synthetic media unit")
    header = struct.pack("!4sQI", magic, sequence, size)
    seed = hashlib.sha256(header).digest()
    body = (seed * ((size - len(header) + len(seed) - 1) // len(seed)))[:size-len(header)]
    return header + body


def multimedia_messages():
    """Create paired voice, video, interactive and bulk application traffic."""
    messages = []
    for source in (11, 22):
        for sequence in range(4):
            messages.append(SimulationMessage(
                source, sequence + 1, 1,
                _unit_payload(_AUDIO_MAGIC, sequence, 96),
                DeliveryPolicy.BEST_EFFORT,
                sequence * 20_000_000,
            ))
            messages.append(SimulationMessage(
                source, sequence + 5, 2,
                _unit_payload(_VIDEO_MAGIC, sequence, 900),
                DeliveryPolicy.BEST_EFFORT,
                sequence * 33_000_000,
            ))
        messages.append(SimulationMessage(
            source, 9, 3, _unit_payload(b"ASID", 0, 160),
            DeliveryPolicy.RELIABLE, 10_000_000,
        ))
        messages.append(SimulationMessage(
            source, 10, 4, _unit_payload(b"ASBL", 0, 1200),
            DeliveryPolicy.RELIABLE, 0,
        ))
    return tuple(messages)


def run_multimedia_simulation(model, config=None):
    """Run bidirectional audio/video/data payloads through MAC and OFDM PHY."""
    simulation_config = config if config is not None else SimulationConfig()
    report = run_simulation(model, multimedia_messages(), simulation_config)
    rows = report["deliveries"]
    audio = [row for row in rows if row["stream_id"] == 1]
    video = [row for row in rows if row["stream_id"] == 2]
    report["multimedia"] = {
        "scope": "synthetic media access units over simulated MAC/OFDM/TDD",
        "native_codecs_used": False,
        "capture_devices_opened": False,
        "usrp_hardware_used": False,
        "audio_units_requested": len(audio),
        "audio_units_exact": sum(row["exact"] for row in audio),
        "video_frames_requested": len(video),
        "video_frames_exact": sum(row["exact"] for row in video),
        "directions": sorted({row["source"] for row in rows}),
        "all_payload_sha256_exact": all(row["exact"] for row in rows),
    }
    report["passed"] = bool(
        report["passed"]
        and report["multimedia"]["audio_units_exact"] == len(audio)
        and report["multimedia"]["video_frames_exact"] == len(video)
        and len(report["multimedia"]["directions"]) == 2
    )
    return report
