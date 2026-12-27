"""Combined transport-level multimedia latency/throughput/jitter benchmark."""
import math


def _percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def _track_metrics(rows):
    exact = [row for row in rows if row.get("exact") is True]
    latencies = [row["latency_ns"] for row in exact
                 if type(row.get("latency_ns")) is int and row["latency_ns"] >= 0]
    ordered = sorted(exact, key=lambda row: (row.get("delivered_ns") or 0,
                                             row.get("request_id", 0)))
    delay_variation = [
        abs(ordered[i]["latency_ns"] - ordered[i-1]["latency_ns"])
        for i in range(1, len(ordered))
        if type(ordered[i].get("latency_ns")) is int
        and type(ordered[i-1].get("latency_ns")) is int
    ]
    return {
        "requested_units": len(rows),
        "delivered_exact_units": len(exact),
        "delivery_ratio": len(exact) / len(rows) if rows else 1.0,
        "missing_units": len(rows) - len(exact),
        "continuity": "continuous" if len(exact) == len(rows) else "gaps",
        "mean_latency_ns": sum(latencies) / len(latencies) if latencies else 0.0,
        "p50_latency_ns": _percentile(latencies, 0.50),
        "p95_latency_ns": _percentile(latencies, 0.95),
        "max_latency_ns": max(latencies, default=0),
        "mean_absolute_delay_variation_ns": (
            sum(delay_variation) / len(delay_variation) if delay_variation else 0.0
        ),
    }


def benchmark_multimedia_report(report):
    """Summarize a run_multimedia_simulation report without inventing PSNR.

    Video quality is reported as exact access-unit integrity and frame
    delivery ratio. PSNR/SSIM require decoded reference pixels and are not
    claimed for synthetic transport payloads.
    """
    if not isinstance(report, dict) or not isinstance(report.get("deliveries"), list):
        raise ValueError("expected multimedia simulation report")
    rows = report["deliveries"]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid delivery row")
    audio = [row for row in rows if row.get("stream_id") == 1]
    video = [row for row in rows if row.get("stream_id") == 2]
    delivered_bytes = sum(row.get("bytes", 0) for row in rows if row.get("exact") is True)
    elapsed_ns = report.get("elapsed_ns", 0)
    if type(elapsed_ns) is not int or elapsed_ns < 0:
        raise ValueError("invalid simulation elapsed time")
    throughput = delivered_bytes * 8 * 1_000_000_000 / elapsed_ns if elapsed_ns else 0.0
    audio_metrics = _track_metrics(audio)
    video_metrics = _track_metrics(video)
    exact = all(row.get("exact") is True for row in rows)
    passed = bool(report.get("passed") and exact and
                  audio_metrics["delivered_exact_units"] == len(audio) and
                  video_metrics["delivered_exact_units"] == len(video))
    return {
        "status": "PASS" if passed else "INCOMPLETE",
        "scope": "simulated MAC/OFDM/TDD transport; synthetic media units",
        "elapsed_ns": elapsed_ns,
        "delivered_bytes": delivered_bytes,
        "aggregate_goodput_bps": throughput,
        "audio": audio_metrics,
        "video": video_metrics,
        "video_quality": {
            "exact_access_unit_ratio": video_metrics["delivery_ratio"],
            "frame_delivery_ratio": video_metrics["delivery_ratio"],
            "psnr_db": None,
            "ssim": None,
            "note": "PSNR/SSIM not measured because this transport scenario uses synthetic encoded-unit bytes, not decoded reference pixels.",
        },
        "all_application_payloads_exact": exact,
        "simulation_passed": bool(report.get("passed")),
    }


def benchmark_multimedia_simulation(model, config=None):
    from adaptive_sdr.multimedia.integrated_simulation import run_multimedia_simulation
    return benchmark_multimedia_report(run_multimedia_simulation(model, config))


def benchmark_multimedia_stack(model, *, transport_config=None, audio_frames=100,
                               video_frames=60, video_config=None, h264_options=None):
    """Run transport, native Opus and native H.264 checks in one report.

    The transport leg is a bidirectional simulated OFDM/TDD run. Opus and
    H.264 legs are independent in-memory codec round trips over deterministic
    synthetic media. They are combined for a software benchmark report, not
    represented as one codec stream physically traversing the simulated PHY.
    """
    from adaptive_sdr.multimedia.integrated_simulation import run_multimedia_simulation
    from adaptive_sdr.multimedia.opus_codec import self_test as benchmark_opus
    from adaptive_sdr.multimedia.h264_codec import (
        H264Options, benchmark as benchmark_h264,
    )
    from adaptive_sdr.multimedia.architecture import VideoConfig

    transport = benchmark_multimedia_report(
        run_multimedia_simulation(model, transport_config)
    )
    audio = benchmark_opus(frames=audio_frames)
    video = benchmark_h264(
        VideoConfig() if video_config is None else video_config,
        H264Options() if h264_options is None else h264_options,
        frames=video_frames,
    )
    passed = (transport["status"] == "PASS"
              and audio.get("frames") == audio_frames
              and audio.get("aligned_signal_correlation", 0.0) > 0.8
              and video.get("status") == "PASS"
              and video.get("frames") == video_frames
              and video.get("decoded_frames", video_frames) == video_frames)
    return {
        "status": "PASS" if passed else "INCOMPLETE",
        "scope": "software-only combined transport and native codec benchmark",
        "transport": transport,
        "audio_codec": audio,
        "video_codec": video,
        "video_quality": {
            "psnr_db": video.get("psnr_db"),
            "frames": video.get("frames"),
            "exact_decoded_frames": video.get("decoded_frames", video.get("frames")),
            "note": "PSNR is measured by the native H.264 RGB24 encode/decode round trip; it is not a PHY-delivered visual-quality measurement.",
        },
        "hardware_used": False,
    }
