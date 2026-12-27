# Phase 10.2 — Audio/video device and codec discovery

A read-only capability snapshot is available from the environment used to run
the application:

```powershell
$env:PYTHONPATH = "$PWD\src"
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run --no-capture-output -n asdr-sdr python -m adaptive_sdr.multimedia.capabilities
```

The command emits a versioned JSON report. It never creates an audio or video
stream, starts a codec context, opens an SDR, or transmits anything. Device
labels may be local personal information; the command does not upload them.
A second laptop and a webcam are **not required**.

## Providers and evidence

| Probe | What it reports |
| --- | --- |
| `audio` | Sounddevice/PortAudio devices, directional channel counts, host API, advertised default rate and direction-valid default indices |
| `camera` | Qt Multimedia camera descriptions and default indicator, without creating a capture session |
| `windows_camera_inventory` | Present Windows PnP devices in the Camera class and their device status, without opening a camera |
| `pyav` | PyAV encoder and decoder registrations for Opus and H.264 |
| `ffmpeg` | FFmpeg executable encoder and decoder listings, separately from PyAV |

All providers are optional and loaded in separate subprocesses with a
configurable per-provider timeout (25 seconds by default). A missing optional
module or executable is reported as unavailable; a failed dependency,
driver query, crash, timeout, or malformed response is reported as an error.
Windows PnP inventory is not applicable outside Windows. Other successful
probes remain available when one provider fails.

- `available` means the provider completed its query. The device list can
  legitimately be empty.
- `unavailable` means the optional provider was not found.
- `error` means an attempted query failed.
- `not_applicable` means the probe does not apply to this platform.
- Summary counts are null when enumeration did not succeed; zero means
  successful enumeration returned no matching devices.

Camera enumeration through Qt is distinct from Windows PnP device inventory.
A Camera-class entry is not proof of usable video capture. An empty PnP
inventory does not establish that every possible camera interface is absent.
Device indices are snapshot-local, not persistent hardware identifiers.
The audio default rate is an advertisement rather than an actual tested
stream configuration. Neither selected sample-rate support nor device access
permissions are verified until a later explicit open.

Codec results distinguish registered software encoder/decoder pairs from
registered GPU/platform acceleration candidates. Opus software candidates
are libopus and native opus; H.264 software encoders are libx264 and
libopenh264. Hardware/platform candidates (e.g. NVENC and QSV) are listed
separately; their presence in the registry does not prove GPU support, driver
compatibility, successful codec creation or achievable real-time speed.
PyAV and the FFmpeg executable may use different linked FFmpeg builds; their
results must not be combined into a single pretend round-trip capability.

Later milestones will explicitly open selected audio devices and verify
codec encoding/decoding. No automatic activation or configuration change is
introduced by this milestone. No new package is required for the discovery
module itself, and the existing Radioconda environments are unchanged.

## Testing

Unit tests use simulated provider responses to exercise absent devices,
missing providers, broken imports, audio direction and defaults, camera
metadata, Windows PnP inventory, separate codec registrations, subprocess
crashes and timeouts, and JSON report semantics. A real isolated worker also
checks the result envelope without requiring a specific installed codec.
Use the discovery command above for actual Windows device and codec
inventory, then continue with explicit media I/O testing in later milestones.
