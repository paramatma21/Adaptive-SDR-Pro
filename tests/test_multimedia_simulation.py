import hashlib
import wave
import io
import struct
import zlib
import pytest
from adaptive_sdr.phy.multimedia_simulation import fragment,reassemble,simulate_transfer
from adaptive_sdr.phy.adaptive_link import AdaptiveLink,LinkProfile
from adaptive_sdr.phy.advanced_channel import WirelessChannel

A=LinkProfile("BPSK","repetition")
B=LinkProfile("QPSK","ldpc")
def controller():
    return AdaptiveLink([A,B],{A:[(20,1),(40,1)],B:[(20,0),(40,1)]})

def png():
    def chunk(t,d):
        return struct.pack("!I",len(d))+t+d+struct.pack("!I",zlib.crc32(t+d))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack("!IIBBBBB",1,1,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(b"\x00\xff\x00\x00"))+chunk(b"IEND",b"")

def wav():
    f=io.BytesIO()
    with wave.open(f,"wb") as w:
        w.setparams((1,2,8000,0,"NONE","not compressed"))
        w.writeframes(b"\x00\x01"*32)
    return f.getvalue()

@pytest.mark.parametrize("data",[b"",b"abc",bytes(range(256)),png(),wav()])
def test_fragments(data):
    p=fragment(data,17)
    assert reassemble(p[::-1]+p[:1])==data

@pytest.mark.parametrize("data",[png(),wav(),bytes(range(128)),b""])
def test_transfer(data):
    r=simulate_transfer(data,controller(),WirelessChannel(snr_db=40),chunk_size=64)
    assert r.recovered==data
    assert r.sha256==hashlib.sha256(data).hexdigest()
    assert r.received==r.packets

def test_switch():
    r=simulate_transfer(bytes(range(128)),controller(),chunk_size=64,snr_schedule=[20,40])
    assert r.recovered==bytes(range(128))
    assert r.profiles==(A,B)

def test_missing():
    assert reassemble(fragment(b"abc",1)[:-1]) is None

def test_corrupt():
    p=fragment(b"abc")
    with pytest.raises(ValueError): reassemble([p[0][:-1]+b"x"])

def test_mixed():
    with pytest.raises(ValueError): reassemble(fragment(b"a")+fragment(b"b"))

def test_outage():
    r=simulate_transfer(b"test",controller(),snr_schedule=[-10],max_attempts=2)
    assert r.recovered is None and r.attempts==2 and r.transmitted_samples==0

def test_invalid():
    with pytest.raises(ValueError): fragment(b"x",0)
    with pytest.raises(ValueError): simulate_transfer(b"x",controller(),max_attempts=0)


# Phase 10.18–10.19: bidirectional multimedia access-unit transport and metrics.
from pathlib import Path
from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.multimedia.benchmark import benchmark_multimedia_report
from adaptive_sdr.multimedia.integrated_simulation import (
    multimedia_messages,
    run_multimedia_simulation,
)

_PHASE10_MODEL = CompactModel.load(
    Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
)


def test_bidirectional_multimedia_voice_video_and_data_delivery():
    report = run_multimedia_simulation(_PHASE10_MODEL)
    assert report["passed"]
    assert len(multimedia_messages()) == 20
    assert report["multimedia"]["audio_units_exact"] == 8
    assert report["multimedia"]["video_frames_exact"] == 8
    assert report["multimedia"]["directions"] == [11, 22]
    assert report["multimedia"]["all_payload_sha256_exact"]
    assert not report["multimedia"]["native_codecs_used"]
    assert not report["multimedia"]["usrp_hardware_used"]


def test_multimedia_benchmark_reports_latency_throughput_jitter_and_video_integrity():
    report = run_multimedia_simulation(_PHASE10_MODEL)
    result = benchmark_multimedia_report(report)
    assert result["status"] == "PASS"
    assert result["aggregate_goodput_bps"] > 0
    assert result["audio"]["delivery_ratio"] == 1.0
    assert result["audio"]["continuity"] == "continuous"
    assert result["video"]["delivery_ratio"] == 1.0
    assert result["video"]["missing_units"] == 0
    assert result["video_quality"]["psnr_db"] is None


def test_combined_multimedia_benchmark_reports_native_codec_quality(monkeypatch):
    from adaptive_sdr.multimedia import benchmark as benchmark_module

    monkeypatch.setattr(
        "adaptive_sdr.multimedia.opus_codec.self_test",
        lambda frames: {"frames": frames, "aligned_signal_correlation": 0.95},
    )
    monkeypatch.setattr(
        "adaptive_sdr.multimedia.h264_codec.benchmark",
        lambda config, options, frames: {
            "status": "PASS", "frames": frames, "decoded_frames": frames,
            "psnr_db": 38.5,
        },
    )
    result = benchmark_module.benchmark_multimedia_stack(
        _PHASE10_MODEL, audio_frames=20, video_frames=12
    )
    assert result["status"] == "PASS"
    assert result["audio_codec"]["aligned_signal_correlation"] == 0.95
    assert result["video_quality"]["psnr_db"] == 38.5
    assert result["video_quality"]["exact_decoded_frames"] == 12
    assert not result["hardware_used"]
