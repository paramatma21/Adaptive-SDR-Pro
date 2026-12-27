"""Phase 10.2: passive multimedia discovery, independent of capture/playback.

Each optional backend is queried in a disposable, time-bounded process. No
audio/video stream is opened, codec context started, or RF device accessed.
A registration or device listing is not proof of working real-time I/O.
"""
import argparse
from dataclasses import dataclass, asdict
from enum import Enum
import importlib
import json
import math
import re
import shutil
import subprocess
import sys


class ProbeState(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    ERROR = "error"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class ProbeResult:
    backend: str
    state: ProbeState
    detail: str
    data: dict


def _result(backend, state, detail, **data):
    return ProbeResult(backend, state, detail, data)


def _detail(exc):
    return f"{type(exc).__name__}: {exc}"[:1500]


def _optional_import(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        # A missing transitive native/runtime dependency is a broken backend,
        # not a clean absence of the requested optional module.
        if exc.name and (name == exc.name or name.startswith(exc.name + ".")):
            return None
        raise


def _default_index(value, devices, direction):
    try:
        index = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return index if any(d["index"] == index and d[direction] > 0 for d in devices) else None


def _audio():
    sd = _optional_import("sounddevice")
    if sd is None:
        return _result("audio", ProbeState.UNAVAILABLE, "sounddevice not installed")
    hostapis = sd.query_hostapis()
    devices = []
    for index, item in enumerate(sd.query_devices()):
        rate = float(item["default_samplerate"])
        api_index = int(item["hostapi"])
        devices.append({
            "index": index,
            "name": str(item["name"]),
            "host_api": str(hostapis[api_index]["name"]) if 0 <= api_index < len(hostapis) else None,
            "input_channels": max(0, int(item["max_input_channels"])),
            "output_channels": max(0, int(item["max_output_channels"])),
            "default_sample_rate_hz": rate if math.isfinite(rate) and rate > 0 else None,
        })
    default_in, default_out = sd.default.device[0], sd.default.device[1]
    return _result("audio", ProbeState.AVAILABLE, "PortAudio device enumeration completed",
                   provider="sounddevice", devices=devices,
                   default_input_index=_default_index(default_in, devices, "input_channels"),
                   default_output_index=_default_index(default_out, devices, "output_channels"))


def _camera():
    qt = _optional_import("PySide6.QtMultimedia")
    if qt is None:
        return _result("camera", ProbeState.UNAVAILABLE, "PySide6.QtMultimedia not installed")
    core = importlib.import_module("PySide6.QtCore")
    app = core.QCoreApplication.instance()
    if app is None:
        app = core.QCoreApplication(["adaptive-sdr-camera-enumeration"])
    # Retain the QCoreApplication for the entire query; no QCamera or
    # QMediaCaptureSession is constructed.
    default = qt.QMediaDevices.defaultVideoInput()
    default_id = bytes(default.id()) if not default.isNull() else None
    devices = []
    for index, device in enumerate(qt.QMediaDevices.videoInputs()):
        dev_id = bytes(device.id())
        devices.append({"index": index, "name": str(device.description()),
                        "default": default_id is not None and dev_id == default_id})
    return _result("camera", ProbeState.AVAILABLE, "Qt camera enumeration completed",
                   provider="qt_multimedia", devices=devices)


def _windows_camera_inventory():
    if sys.platform != "win32":
        return _result("windows_camera_inventory", ProbeState.NOT_APPLICABLE,
                       "Windows PnP inventory only applies on Windows")
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        return _result("windows_camera_inventory", ProbeState.UNAVAILABLE,
                       "Windows PowerShell not found")
    script = (
        "$ErrorActionPreference='Stop'; "
        "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); "
        "$items=@(Get-PnpDevice -PresentOnly | Where-Object {$_.Class -eq 'Camera'} | "
        "Select-Object FriendlyName,Status); ConvertTo-Json -InputObject $items -Compress"
    )
    p = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", script],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=15)
    if p.returncode:
        raise RuntimeError("PnP query failed: " + p.stderr.strip()[:1000])
    rows = json.loads(p.stdout)
    if not isinstance(rows, list):
        raise ValueError("unexpected PnP result")
    return _result("windows_camera_inventory", ProbeState.AVAILABLE,
                   "Windows Camera-class inventory; not capture API verification",
                   provider="windows_pnp", devices=[
                       {"name": str(row.get("FriendlyName") or "(unnamed camera device)"),
                        "status": str(row.get("Status") or "unknown")} for row in rows
                   ])


# Registration preference only. Hardware candidates are never selected as
# software defaults. Usability requires later explicit codec open/round-trip.
CODEC_CANDIDATES = {
    "opus": {"encoders": ("libopus", "opus"), "decoders": ("opus", "libopus"),
             "hardware_encoders": ()},
    "h264": {"encoders": ("libx264", "libopenh264"),
             "decoders": ("h264",),
             "hardware_encoders": ("h264_nvenc", "h264_qsv", "h264_amf",
                                   "h264_mf", "h264_vaapi", "h264_videotoolbox")},
}


def _codec_inventory(check):
    result = {}
    for codec, groups in CODEC_CANDIDATES.items():
        kind = "audio" if codec == "opus" else "video"
        matches = {}
        for group, names in groups.items():
            mode = "r" if group == "decoders" else "w"
            matches[group] = [name for name in names if check(name, mode, kind)]
        matches["software_roundtrip_registered"] = bool(matches["encoders"] and matches["decoders"])
        result[codec] = matches
    return result


def _pyav():
    av = _optional_import("av")
    if av is None:
        return _result("pyav", ProbeState.UNAVAILABLE, "PyAV not installed")

    unknown_codec = getattr(getattr(av.codec, "codec", None), "UnknownCodecError", ValueError)

    def check(name, mode, kind):
        try:
            codec = av.codec.Codec(name, mode)
        except (ValueError, LookupError, unknown_codec):
            return False
        # PyAV aliases may resolve to a registered implementation; report
        # requested registry name, and avoid accepting the wrong media type.
        return codec.type == kind and bool(codec.is_encoder if mode == "w" else codec.is_decoder)

    return _result("pyav", ProbeState.AVAILABLE, "PyAV codec registry queried; codecs not opened",
                   version=str(av.__version__), codecs=_codec_inventory(check))


_FFMPEG_ENTRY = re.compile(r"^\s*([VAS][A-Z.]{5})\s+(\S+)(?:\s|$)")


def _parse_ffmpeg_registry(output):
    found = {}
    for line in output.splitlines():
        m = _FFMPEG_ENTRY.match(line)
        if m and m.group(2) != "=":
            found[m.group(2)] = {"A": "audio", "V": "video", "S": "subtitle"}[m.group(1)[0]]
    return found


def _ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable is None:
        return _result("ffmpeg", ProbeState.UNAVAILABLE, "FFmpeg executable not found on PATH")

    def query(flag):
        p = subprocess.run([executable, "-hide_banner", flag], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=8)
        if p.returncode:
            raise RuntimeError(f"FFmpeg {flag} failed: {p.stderr.strip()[:1000]}")
        return p.stdout + "\n" + p.stderr

    encoders = _parse_ffmpeg_registry(query("-encoders"))
    decoders = _parse_ffmpeg_registry(query("-decoders"))
    if not encoders or not decoders:
        raise ValueError("FFmpeg registry output could not be interpreted")
    return _result("ffmpeg", ProbeState.AVAILABLE, "FFmpeg codec registry queried; codecs not opened",
                   codecs=_codec_inventory(
                       lambda name, mode, kind: (encoders if mode == "w" else decoders).get(name) == kind))


_PROBES = {"audio": _audio, "camera": _camera, "windows_camera_inventory": _windows_camera_inventory,
           "pyav": _pyav, "ffmpeg": _ffmpeg}
_MARKER = "ASDR_CAPABILITY_RESULT="


def _worker(name):
    try:
        return _PROBES[name]()
    except Exception as exc:
        return _result(name, ProbeState.ERROR, _detail(exc))


def _isolated_probe(name, timeout_s):
    try:
        p = subprocess.run([sys.executable, "-m", __name__ if __name__ != "__main__" else
                            "adaptive_sdr.multimedia.capabilities", "--_probe", name],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout_s)
        if p.returncode:
            raise RuntimeError(f"probe process exited {p.returncode}: {p.stderr.strip()[:1000]}")
        matches = [line[len(_MARKER):] for line in p.stdout.splitlines() if line.startswith(_MARKER)]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous probe result")
        data = json.loads(matches[0])
        if data["backend"] != name or not isinstance(data["detail"], str) or not isinstance(data["data"], dict):
            raise ValueError("invalid probe result")
        return ProbeResult(name, ProbeState(data["state"]), data["detail"], data["data"])
    except Exception as exc:
        return _result(name, ProbeState.ERROR, _detail(exc))


def _summary(probes):
    audio, camera = probes["audio"], probes["camera"]
    camera_devices = camera.data.get("devices", [])
    inventory = probes["windows_camera_inventory"]
    inputs = sum(d["input_channels"] > 0 for d in audio.data.get("devices", []))
    outputs = sum(d["output_channels"] > 0 for d in audio.data.get("devices", []))
    # None means unknown/unavailable, distinct from successful enumeration of zero.
    return {
        "audio_inputs": inputs if audio.state == ProbeState.AVAILABLE else None,
        "audio_outputs": outputs if audio.state == ProbeState.AVAILABLE else None,
        "qt_cameras": len(camera_devices) if camera.state == ProbeState.AVAILABLE else None,
        "windows_camera_class_devices": len(inventory.data.get("devices", []))
        if inventory.state == ProbeState.AVAILABLE else None,
        "pyav_software_codec_registration": {
            name: probes["pyav"].data.get("codecs", {}).get(name, {}).get("software_roundtrip_registered")
            for name in CODEC_CANDIDATES
        },
        "ffmpeg_software_codec_registration": {
            name: probes["ffmpeg"].data.get("codecs", {}).get(name, {}).get("software_roundtrip_registered")
            for name in CODEC_CANDIDATES
        },
        "camera_required": False,
        "capture_or_codec_execution_verified": False,
    }


def detect_capabilities(timeout_s=25):
    """Fresh local snapshot, without importing optional backends in caller."""
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or not 1 <= timeout_s <= 120:
        raise ValueError("probe timeout must be 1..120 seconds")
    probes = {name: _isolated_probe(name, timeout_s) for name in _PROBES}
    return {"schema_version": 1, "platform": sys.platform,
            "probes": {name: asdict(value) for name, value in probes.items()},
            "summary": _summary(probes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=25, help="Seconds per isolated backend")
    parser.add_argument("--_probe", choices=tuple(_PROBES), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._probe:
        print(_MARKER + json.dumps(asdict(_worker(args._probe)), allow_nan=False, ensure_ascii=True))
        return
    print(json.dumps(detect_capabilities(args.timeout), indent=2, allow_nan=False, ensure_ascii=True))


if __name__ == "__main__":
    main()
