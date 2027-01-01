# Phase 16.16 — Complete Integrated Application Validation

## Cross-service acceptance coverage

The unified application now composes the selected UHD radio session with the
live MAC/TDD runtime after explicit peer setup. The default launcher remains
hardware-safe: it discovers devices but does not open a radio until the user
selects and connects one.

Software acceptance coverage includes:
- Dynamic UHD device discovery, radio connection, session ownership and
  ordered shutdown without fixed device serial assumptions.
- Live MAC queue/ARQ integration, receiver-feedback-gated compact ACM,
  bidirectional reliable file delivery and fail-closed feedback handling.
- Secure TDD MAC/PHY encryption in both directions, signed peer identity
  handshake and directional-key rejection.
- PTT/Opus voice, H.264 video packetization/playback/keyframe recovery and
  transfer-service lifecycle using fake MAC/radio/media backends.
- Multi-frequency spectrum scanning, complete primary-user observation
  coverage, stale/low-confidence rejection, receiver-derived PER and safe
  active-radio retune rollback.
- Phase 17 software profiling, throughput/latency/packet-loss, MIMO/cognitive
  software checks, stress validation and matched internal ACM baseline
  comparison.

The GitHub Actions full-suite run is the software regression gate. The latest completed run passed **2,377 tests, 197 subtests, with 43 skipped** (optional native/PyTorch/PyAV dependencies unavailable in the CI image). Tests with
fake UHD/media devices and software IQ do not prove physical RF transmission,
shared-clock alignment, actual audio/video quality over RF, or legal spectrum
availability. Physical hardware validation remains a separate activity.

## Validation commands

Run the complete Phase 16 focused suite on Laptop 1:

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" -m pytest -v tests/test_desktop_*.py tests/test_phase16_architecture.py
```

Then run the complete project software suite:

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" -m pytest -q -ra -W error
```

The developer-reported focused Phase 16 run passed **110 tests**. The latest complete-project CI run passed **2,377 tests, 197 subtests, with 43 skipped**. These results validate software paths with fake devices; they do not establish RF/hardware qualification.

## Validation result

**PASS — 110 focused Phase 16 tests; 2,377 full-suite tests and 197 subtests passed, with 43 skipped.** Physical RF validation remains pending.


## Final GUI integration addendum — 2027-01-01

The unified desktop shell now includes an optional cognitive-radio action on
the Spectrum and Link page. When a `CognitiveRadioService` is injected, the
action runs a full scan, requests a decision using timestamped live receiver
feedback and primary-user observations, and calls the radio owner's retune
callback only for a selected allow-listed frequency. If required feedback is
missing/stale or all channels are blocked, it does not switch frequency.

The live desktop AI status view uses `MacAdaptiveProfileService`, a
read-only adapter over the active MAC receiver-quality endpoint and the exact
adaptive transmitter that prepares queued packets. It displays the accepted
session-bound report age and the transmitter's selected profile; it does not
create a second modulation decision path or inject synthetic feedback.
The generic `AIControllerService` also supports an injected receiver-feedback
provider for deployments that compose an independent `AdvancedAIMacRuntime`.

The default `apps/unified_desktop.py` launcher opens the single Tkinter
application. On explicit user actions, the GUI discovers/selects a compatible
UHD device, connects its radio session, and constructs the live
`UhdMacRuntime` and `MacCommunicationService` after the peer handshake.
The same app provides start/stop for the bidirectional MAC pump, feedback-gated
ACM status, PTT voice enablement, prerecorded H.264 video selection and
playback, reliable file/data transfer, spectrum scanning, and guarded
cognitive channel switching. Device serials are selected dynamically.

The application rebuilds the Communication page after peer setup so controls
for the newly attached MAC, AI and transfer services become available. Audio
and video cannot start until the MAC worker is active. Standalone continuous
radio streams are mutually exclusive with timed MAC/TDD operation.

Session resources now close in reverse dependency order: cognitive service,
video source/encoder/playout, video transport, voice, transfer handler, and
finally MAC runtime. Stopping the peer link releases those resources while
retaining the connected radio; disconnect releases them before radio shutdown.
The GUI clears stale service references even when cleanup reports an error.
Stopping audio or video also removes its closed adapter and rebuilds the page,
so the user can enable PTT or select another video source without reconnecting.
Focused tests cover ordered cleanup, failure cleanup, and media re-enable
controls.

Added tests:
- `tests/test_desktop_cognitive_radio.py`
- `tests/test_mac_receiver_feedback_provider.py`
- `tests/test_secure_bidirectional_mac_runtime.py``
- expanded `tests/test_desktop_ai.py`, `tests/test_desktop_radio.py`,
  and `tests/test_desktop_integration.py`

Software integration is covered with fake UHD/media backends and software
packet paths. It does not prove physical RF transmission, shared-clock
alignment, real wireless media quality, or legal spectrum availability.



## Hardware-time AI/MAC/PHY bridge addendum — 2027-01-01

`UhdTddRadioEndpoint.send_ai_packet` now accepts the desktop AI controller
adapter, obtains the current USRP hardware time, asks the AI runtime to
prepare the packet using its accepted receiver feedback/fallback policy, and
submits the resulting burst through UHD timed TX metadata. Because the
endpoint accepts `TddScheduledPort` subclasses, the same path can use
`SecureTddScheduledPort` so the packet is encrypted at the MAC/PHY boundary.

The default `run()` launcher constructs the single desktop shell and
dynamically composes the live radio/MAC runtime after explicit device selection
and peer setup. The typed `DesktopRuntimeBundle` remains available for
injected test doubles and custom deployments; it is lazy and never opens
hardware by itself. Raw RF TX remains behind the MAC/TDD runtime and the
application's explicit communication controls.
