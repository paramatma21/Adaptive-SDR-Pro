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
4. Connect a physical shared 10 MHz/PPS reference to both radios and enable
   **Both radios share external 10 MHz/PPS**.
5. Establish the peer link on both peers. The runtime checks external reference
   lock, resets each USRP timebase on the next PPS edge, then performs the MAC
   association handshake.
6. Open Communication and start the bidirectional MAC link. File transfer is
   then enabled and uses reliable MAC SDUs.

The desktop app does not expose a raw TX button. Application traffic is
submitted through the MAC runtime. Disconnect closes the MAC worker and its
transfer adapter before the radio session.

## Validation boundary

Automated tests exercise the runtime contracts, queue ownership, background
service, file/data envelope handling, and timed UHD adapters with fake
backends. They do not prove operation over physical RF.

The MAC association handshake in this phase is **not cryptographic device
authentication**. Phase 15 still needs to bind the signed mutual security
handshake, directional key provisioning and fail-closed encrypted TDD codec
to this live runtime. Audio/video capture and playback adapters still need
their concrete media devices and packet callbacks attached. Cognitive-radio
decision inputs and safe active-session retuning also remain to be wired into
the same runtime.
