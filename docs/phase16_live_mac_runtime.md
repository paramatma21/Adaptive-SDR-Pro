# Phase 16 — Live MAC runtime integration

## Implemented software path

The unified desktop application can now compose a live bidirectional MAC packet
pump over an already connected UHD radio session.

The reusable implementation is:

- `adaptive_sdr.mac.runtime.MacNodeRuntime`: one established peer session,
  bounded TX/QoS queue, fragmentation, sequencing, ARQ, receiver-quality
  feedback, receiver-capacity feedback, heartbeat and adaptive PHY preparation.
- `adaptive_sdr.mac.runtime.UhdMacRuntime`: four-message MAC association
  handshake and timed UHD send/receive pump. It completes queue leases using
  local transport results; application delivery is still determined by peer
  ARQ acknowledgements.
- `adaptive_sdr.desktop.services.mac.MacCommunicationService`: serialized
  background worker and application SDU submission/delivery boundary.
- `adaptive_sdr.desktop.services.mac_transfer.MacFileDataTransferService`:
  SHA-256 checked file/data envelopes submitted as reliable application SDUs
  through the same MAC fragmentation and ARQ path.
- `DesktopRuntimeBundle.create_uhd_mac_service`: dynamic composition using
  the radio device selected in the desktop app. It does not select or assume
  any fixed USRP serial number.

## Desktop workflow

1. On each peer, detect and select its UHD device.
2. Use matching center frequency and sample rate. The bundled compact ACM
   model is trained for 4 MS/s; the desktop default is therefore 4 MS/s.
3. Connect the radio. Use complementary MAC addresses and roles on the two
   peers (for example, local 11/peer 22 as initiator, and local 22/peer 11 as
   responder).
4. On each peer, export its public identity, exchange the files, and import
   the other peer's public identity in the desktop page. Use distinct device
   identity IDs and a strong password (at least 12 characters).
5. Connect a physical shared 10 MHz/PPS reference to both radios and enable
   **Both radios share external 10 MHz/PPS**.
6. Establish the peer link on both peers. The runtime checks external reference
   lock, resets each USRP timebase on the next PPS edge, performs the MAC
   association handshake, then authenticates the expected peer and enables
   encrypted TDD packets.
7. Open Communication and start the bidirectional MAC link. File transfer is
   then enabled and uses reliable MAC SDUs.

The desktop app does not expose a raw TX button. Application traffic is
submitted through the MAC runtime. Disconnect closes the MAC worker and its
transfer adapter before the radio session.

## Validation boundary

Automated tests exercise the runtime contracts, queue ownership, background
service, file/data envelope handling, and timed UHD adapters with fake
backends. They do not prove operation over physical RF.

The initial MAC association exchange is not itself cryptographic. The
desktop workflow follows it with the signed mutual device-authentication
exchange, pins the expected peer identity, derives directional keys and
replaces the plain TDD codec with the fail-closed encrypted codec. Secure mode
is enabled by default; disabling it explicitly permits an unencrypted session.
Automated tests cover the signed exchange and encrypted packet codec, but
physical RF validation remains pending. The desktop can attach the PTT/Opus
voice pipeline (native libopus and working audio devices required) and a
prerecorded H.264 video pipeline. Voice uses the live MAC voice QoS queue,
PTT floor control, receiver jitter buffer and playout. Video uses H.264
packetization, bounded MAC SDUs, playback reassembly and reliable keyframe
recovery control. Cognitive-radio decision making still requires a real
primary-user observation provider and a calibrated channel allow-list.


## Subsequent software integration updates

- The desktop radio page now exposes local/peer MAC addresses, initiator/responder
  role, external-timebase confirmation and asynchronous peer-link establishment.
  The default sample rate is 4 MS/s to match the bundled compact ACM model.
- File transfers can use `MacFileDataTransferService`, which submits the
  transfer envelope as a reliable application SDU. The live MAC runtime owns
  fragmentation, sequencing, ARQ, acknowledgements and reassembly.
- `UhdSecurePeerHandshake` performs signed mutual device authentication over
  the established TDD control path and binds the signed exchange to the MAC
  session ID. `UhdMacRuntime.establish(require_secure=True, identity=...,
  trust_store=...)` then replaces the plain port with
  `SecureTddScheduledPort`. Trust is explicit; unknown or unexpected peer
  identities fail closed. The desktop page now creates/loads an encrypted
  local identity, exports its public identity document, imports the expected
  peer's public identity and enables authenticated encryption by default.
  The private-key password is never persisted.
- `RadioConnectionService.capture_spectrum` performs a temporary safe tune,
  bounded IQ capture and restoration of the active link frequency.
  `retune` rejects active streams and the UHD backend rolls back on tune
  failure. `DesktopRuntimeBundle.create_cognitive_radio_service` binds this
  to the active MAC using a transport pause guard. It requires an explicit
  frequency allow-list, calibrated noise power, primary-user observations and
  receiver-derived SNR/SINR and peer ACK/NACK packet-error rate (PER); no synthetic defaults are accepted.

## Current unified desktop integration

The default `apps/unified_desktop.py` launcher now opens the single Tkinter
application. After the user discovers and selects a compatible UHD device,
configures the radio, and establishes the peer link, the application composes
the live `UhdMacRuntime` on that selected device. Device serials are discovered
and selected dynamically; no specific serial is assumed.

The same Communication page now exposes:
- Feedback-gated compact-ACM modulation state from the live MAC transmitter.
  The UI shows the selected modulation/coding when a fresh peer report is
  accepted, and shows the robust BPSK fallback while feedback is unavailable.
- PTT voice using the shared MAC voice queue, background 20 ms capture/playout,
  Opus, jitter buffering and floor control.
- Prerecorded H.264 video selection, frame-paced background encoding,
  fragmentation/reassembly, playback and MAC keyframe-recovery control.
- Reliable file transfer through the live MAC fragmentation, sequencing, ARQ,
  acknowledgement and reassembly path.

The Spectrum and Link page now provides multi-frequency IQ scanning and a
bounded waterfall history. Cognitive switching can be enabled only after a
live MAC link is running and an external primary-user observation JSON source
is selected. The source must provide a fresh, complete observation for every
candidate frequency. Receiver SNR/SINR and peer-reported ACK/NACK PER are read
from the active MAC session. Missing, stale, incomplete or low-confidence
observations prevent switching. Retune runs under a MAC transport pause guard
and restores both original RX/TX frequencies if a tune fails. Policy power
and rate recommendations remain advisory and do not change UHD TX gain.

These are software integration paths exercised with fake backends and
software-only tests. They do not establish physical RF operation or live
media quality over the air. The desktop media extras (native Opus/audio
devices and PyAV/FFmpeg for H.264) must be installed on the target machine.


The credential store is `~/.adaptive_sdr/identity.json`. It contains the
password-encrypted Ed25519 private key and explicitly pinned peer public keys.
Back up this file securely. If the passphrase is lost, the private identity
cannot be recovered; create a new identity and explicitly re-pin peers.


External primary-user observations can be supplied with
`JsonPrimaryUserObservationProvider`. Its version-1 JSON document contains
`observed_ns` in the selected clock domain and an `observations` array of
`frequency_hz`, `detected`, and `confidence` values. The provider rejects
malformed, future-dated, duplicate-frequency or stale observations by
returning an empty set; the decision service then makes no channel switch.
The timestamp must use the same host monotonic clock as the desktop provider
(`time.monotonic_ns()`). The MAC receiver-feedback provider separately uses
the connected radio's hardware clock.
