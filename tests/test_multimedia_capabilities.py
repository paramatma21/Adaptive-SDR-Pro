"""Passive capability detection must also work on a device-free development PC."""
import json
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from adaptive_sdr.multimedia import capabilities as c


class TestCapabilities(unittest.TestCase):
    def test_sounddevice_directions_default_and_rate(self):
        devices = [
            dict(name="mic", hostapi=0, max_input_channels=1, max_output_channels=0, default_samplerate=48000),
            dict(name="speakers", hostapi=1, max_input_channels=0, max_output_channels=2, default_samplerate=44100),
            dict(name="duplex", hostapi=0, max_input_channels=2, max_output_channels=2, default_samplerate=float("nan")),
        ]
        sd = SimpleNamespace(query_devices=Mock(return_value=devices),
                             query_hostapis=Mock(return_value=[dict(name="WASAPI"), dict(name="MME")]),
                             default=SimpleNamespace(device=(0, 1)))
        with patch.object(c, "_optional_import", return_value=sd):
            result = c._audio()
        self.assertEqual(result.state, c.ProbeState.AVAILABLE)
        self.assertEqual(result.data["devices"][1]["host_api"], "MME")
        self.assertIsNone(result.data["devices"][2]["default_sample_rate_hz"])
        self.assertEqual((result.data["default_input_index"], result.data["default_output_index"]), (0, 1))
        json.dumps(c.asdict(result), allow_nan=False)
        self.assertIsNone(c._default_index(1, result.data["devices"], "input_channels"))
        self.assertIsNone(c._default_index(-1, result.data["devices"], "output_channels"))

    def test_no_audio_device_vs_backend_missing(self):
        sd = SimpleNamespace(query_devices=lambda: [], query_hostapis=lambda: [],
                             default=SimpleNamespace(device=(-1, -1)))
        with patch.object(c, "_optional_import", return_value=sd):
            result = c._audio()
        self.assertEqual(result.state, c.ProbeState.AVAILABLE)
        self.assertEqual(result.data["devices"], [])
        with patch.object(c, "_optional_import", return_value=None):
            self.assertEqual(c._audio().state, c.ProbeState.UNAVAILABLE)
            self.assertEqual(c._camera().state, c.ProbeState.UNAVAILABLE)
            self.assertEqual(c._pyav().state, c.ProbeState.UNAVAILABLE)

    def test_missing_transitive_dependency_is_error(self):
        with patch.object(c.importlib, "import_module", side_effect=ModuleNotFoundError(name="sounddevice")):
            self.assertIsNone(c._optional_import("sounddevice"))
        with patch.object(c.importlib, "import_module", side_effect=ModuleNotFoundError(name="_sounddevice")):
            self.assertEqual(c._worker("audio").state, c.ProbeState.ERROR)

    def test_qt_camera_only_enumerates(self):
        device = SimpleNamespace(id=lambda: b"test", isNull=lambda: False, description=lambda: "Camera")
        qt = SimpleNamespace(QMediaDevices=SimpleNamespace(defaultVideoInput=lambda: device,
                            videoInputs=lambda: [device]))
        app = SimpleNamespace(instance=lambda: object())
        core = SimpleNamespace(QCoreApplication=app)
        with patch.object(c, "_optional_import", return_value=qt), patch.object(c.importlib, "import_module", return_value=core):
            result = c._camera()
        self.assertEqual(result.data["devices"], [{"index": 0, "name": "Camera", "default": True}])
        # No QCamera or capture class is even present in the fake module.
        qt.QMediaDevices.videoInputs = lambda: []
        with patch.object(c, "_optional_import", return_value=qt), patch.object(c.importlib, "import_module", return_value=core):
            self.assertEqual(c._camera().data["devices"], [])

    def test_windows_camera_class_inventory(self):
        with patch.object(c.sys, "platform", "linux"):
            self.assertEqual(c._windows_camera_inventory().state, c.ProbeState.NOT_APPLICABLE)
        p = SimpleNamespace(returncode=0, stdout='[{"FriendlyName":"Camera A","Status":"OK"}]', stderr="")
        with patch.object(c.sys, "platform", "win32"), patch.object(c.shutil, "which", return_value="powershell.exe"), patch.object(c.subprocess, "run", return_value=p) as run:
            result = c._windows_camera_inventory()
        self.assertEqual(result.data["devices"], [{"name": "Camera A", "status": "OK"}])
        cmd = run.call_args.args[0]
        self.assertIn("Get-PnpDevice -PresentOnly", cmd[-1])
        self.assertIn("'Camera'", cmd[-1])

    def test_codec_software_and_hardware_separate(self):
        present = {("libopus", "w", "audio"), ("opus", "r", "audio"),
                   ("h264", "r", "video"), ("h264_nvenc", "w", "video")}
        results = c._codec_inventory(lambda *args: args in present)
        self.assertTrue(results["opus"]["software_roundtrip_registered"])
        self.assertFalse(results["h264"]["software_roundtrip_registered"])
        self.assertEqual(results["h264"]["hardware_encoders"], ["h264_nvenc"])
        self.assertEqual(results["h264"]["encoders"], [])

    def test_pyav_metadata_only(self):
        supported = {("libopus", "w"): "audio", ("opus", "r"): "audio",
                     ("libx264", "w"): "video", ("h264", "r"): "video",
                     ("h264_nvenc", "w"): "video"}

        class UnknownCodecError(Exception):
            pass

        def codec(name, mode):
            if (name, mode) not in supported:
                raise UnknownCodecError(name)
            return SimpleNamespace(type=supported[name, mode], is_encoder=mode=="w", is_decoder=mode=="r")

        av = SimpleNamespace(__version__="test", codec=SimpleNamespace(
            Codec=codec, codec=SimpleNamespace(UnknownCodecError=UnknownCodecError)))
        with patch.object(c, "_optional_import", return_value=av):
            result = c._pyav()
        self.assertTrue(result.data["codecs"]["h264"]["software_roundtrip_registered"])
        self.assertTrue(result.data["codecs"]["opus"]["software_roundtrip_registered"])
        self.assertEqual(result.data["codecs"]["h264"]["hardware_encoders"], ["h264_nvenc"])

    def test_ffmpeg_parser_and_backend_boundaries(self):
        enc = "Encoders:\n V..... = Video\n V....D libx264 H.264\n A..... libopus Opus\n V..... h264_nvenc GPU\n"
        dec = "Decoders:\n VFS..D h264 H.264\n A....D opus Opus\n"
        self.assertEqual(c._parse_ffmpeg_registry(enc), {"libx264": "video", "libopus": "audio", "h264_nvenc": "video"})
        with patch.object(c.shutil, "which", return_value="ffmpeg"), patch.object(c.subprocess, "run",
                side_effect=[SimpleNamespace(returncode=0, stdout=enc, stderr=""),
                             SimpleNamespace(returncode=0, stdout=dec, stderr="")]) as run:
            result = c._ffmpeg()
        self.assertTrue(result.data["codecs"]["h264"]["software_roundtrip_registered"])
        self.assertTrue(result.data["codecs"]["opus"]["software_roundtrip_registered"])
        self.assertEqual([call.args[0][-1] for call in run.call_args_list], ["-encoders", "-decoders"])
        with patch.object(c.shutil, "which", return_value=None):
            self.assertEqual(c._ffmpeg().state, c.ProbeState.UNAVAILABLE)

    def test_probe_crash_timeout_and_malformed_result(self):
        for response in (SimpleNamespace(returncode=1, stderr="crash", stdout=""),
                         SimpleNamespace(returncode=0, stderr="", stdout="no result"),
                         SimpleNamespace(returncode=0, stderr="", stdout=c._MARKER+"{}")):
            with patch.object(c.subprocess, "run", return_value=response):
                self.assertEqual(c._isolated_probe("audio", 5).state, c.ProbeState.ERROR)
        with patch.object(c.subprocess, "run", side_effect=subprocess.TimeoutExpired("probe", 2)):
            self.assertEqual(c._isolated_probe("audio", 5).state, c.ProbeState.ERROR)
        result = c._result("audio", c.ProbeState.AVAILABLE, "ok", devices=[])
        output = "native logging\n" + c._MARKER + json.dumps(c.asdict(result)) + "\n"
        with patch.object(c.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="", stdout=output)) as run:
            self.assertEqual(c._isolated_probe("audio", 3), result)
        self.assertEqual(run.call_args.kwargs["timeout"], 3)

    def test_summary_unknown_vs_zero_and_no_camera_requirement(self):
        probes = {n: c._result(n, c.ProbeState.UNAVAILABLE, "absent") for n in c._PROBES}
        probes["audio"] = c._result("audio", c.ProbeState.AVAILABLE, "ok", devices=[])
        probes["camera"] = c._result("camera", c.ProbeState.AVAILABLE, "ok", devices=[])
        with patch.object(c, "_isolated_probe", side_effect=lambda name, timeout: probes[name]):
            report = c.detect_capabilities()
        summary = report["summary"]
        self.assertEqual((summary["audio_inputs"], summary["audio_outputs"], summary["qt_cameras"]), (0, 0, 0))
        self.assertIsNone(summary["windows_camera_class_devices"])
        self.assertIsNone(summary["pyav_software_codec_registration"]["opus"])
        self.assertFalse(summary["camera_required"])
        self.assertFalse(summary["capture_or_codec_execution_verified"])
        json.dumps(report, allow_nan=False)
        for invalid in (True, 0, 121, float("nan"), "5"):
            with self.assertRaises(ValueError):
                c.detect_capabilities(invalid)

    def test_real_isolated_worker_and_json(self):
        # No hardware assumption; only require a valid result envelope.
        result = c._isolated_probe("pyav", 25)
        self.assertEqual(result.backend, "pyav")
        self.assertIn(result.state, tuple(c.ProbeState))
        self.assertNotIn("missing or ambiguous probe result", result.detail)
        json.dumps(c.asdict(result), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
