# Phase 15 — Security and Networking

## Implemented software

- **15.1 Secure communication architecture:** security primitives are isolated under `adaptive_sdr.security`; networking is under `adaptive_sdr.networking`.
- **15.2 Device authentication:** Ed25519 device identities and explicit pinned-key `TrustStore`. Discovery does not establish trust automatically.
- **15.3 Secure session establishment:** signed, mutually authenticated handshake with fresh X25519 ephemeral keys and transcript binding.
- **15.4 Encryption/decryption:** AES-256-GCM with independent directional keys.
- **15.5 Key generation/management:** cryptographically generated identity and ephemeral keys; encrypted PKCS#8 PEM export/import; explicit trust pinning and fingerprint.
- **15.6 Message integrity:** AES-GCM authentication tag covers ciphertext and associated packet metadata.
- **15.7 Replay protection:** bounded sliding sequence window; duplicates and stale packets are rejected after authentication.
- **15.8 Secure packet handling:** `SecurePacketHandler` protects MAC payloads while retaining MAC addressing, packet kind, stream, delivery policy and the existing MAC CRC layer. `SecureMacPacketCodec` applies authenticated encryption before MAC serialization and decrypts only after MAC header/CRC validation; it is fail-closed and has no plaintext fallback. `SecureTddScheduledPort` binds this codec directly into the existing software TDD MAC/PHY endpoint. Authentication failures are counted as malformed input and are not delivered.
- **15.9 Network discovery:** bounded versioned UDP multicast advertisements.
- **15.10 Device-to-device communication:** UDP secure peer transport for explicitly authenticated sessions.
- **15.11 Multi-node support:** one transport can maintain independent secure channels for multiple named peers; node registry tracks multiple discovered nodes.
- **15.12 Network monitoring:** TTL-based node online state and heartbeat-based peer health telemetry.
- **15.13 Validation:** `tests/test_security_phase15.py` and `tests/test_networking_phase15.py` now contain **16 focused tests** covering the secure MAC wire codec, encryption, replay rejection and networking. The complete project suite also passed **2,140 tests and 237 subtests**, with **0 skipped and 0 failed**.

## Security and deployment boundaries

- Install the declared `cryptography` dependency with the project.
- Device trust is intentionally explicit: provision/pin each peer's Ed25519 public key fingerprint through a trusted out-of-band process. An unauthenticated discovery advertisement must never be treated as proof of identity.
- The handshake is an API-level protocol. The caller is responsible for transporting the encoded offer and response over a bounded control path and for storing provisioned identity keys securely.
- Encrypted private-key PEM export requires a password of at least 12 bytes. Production deployments should use a dedicated secret store or hardware-backed key protection and a stronger credential policy.
- The UDP peer transport is a software networking path. It is not an RF/USRP transport adapter and does not by itself encrypt the existing B210 PHY stream.
- Use `SecureMacPacketCodec` or `SecureTddScheduledPort` at both MAC endpoints with matching established directional session channels to encrypt/decrypt complete serialized MAC packets. The lower-level `SecurePacketHandler` remains available for direct packet protection. The outer MAC CRC remains an error-detection mechanism; AES-GCM supplies cryptographic integrity and authenticity.
- `SecureTddScheduledPort` currently binds encryption into the repository reference TDD/OFDM software endpoint. The secure TDD codec can now be used with `UhdTddRadioEndpoint`, which provides UHD hardware-time TX/RX using timed metadata and finite timed RX commands. Both radios must share an external 10 MHz/PPS reference and reset their hardware clocks on the same PPS edge. Physical RF validation is still required before claiming on-air encrypted multimedia delivery.
- Rekey by establishing a new authenticated session before the 64-bit send sequence is exhausted. A session must not reuse its directional AES-GCM key/nonce sequence after process restart; establish fresh ephemeral keys.
- No key recovery, certificate authority, automated trust-on-first-use, NAT traversal, reliable UDP, congestion control, or RF integration is claimed.

## Validation commands

From the repository root on Laptop 1, with Python 3.12:

```powershell
python -m pip install -e .
python -m pytest -q -ra -W error tests/test_security_phase15.py tests/test_networking_phase15.py
```

Then run the complete software suite:

```powershell
python -m pytest -q -ra -W error
```

## Recorded software validation — 2026-12-31

- Phase 15 focused tests: **16 tests included in the passing full repository CI suite**.
- Complete repository suite: **2,140 passed, 237 subtests passed, 0 skipped, 0 failed**.
- The complete suite was run on Windows with Python 3.12 in the `asdr-sdr` environment after installing the optional AI test dependencies and CUDA-enabled PyTorch.
- Command: `python -m pytest -q -ra -W error`.

These results establish software test coverage only. The UDP peer transport and secure MAC wrapper are software components; the secure TDD wrapper now exercises encryption/decryption at both software MAC/PHY endpoints. The UHD hardware-time TDD transport adapter is now implemented. Two-radio external-reference setup and over-the-air secure packet validation remain pending.


## Secure MAC/PHY endpoint binding addendum — 2027-01-01

- Added `src/adaptive_sdr/security/tdd.py` with `SecureTddScheduledPort`, a `TddScheduledPort` subclass that installs `SecureMacPacketCodec` as the actual `AddressedMacPort` TX/RX codec.
- Added `tests/test_secure_tdd_mac_phy.py` for encrypted TDD MAC/PHY round-trip and wrong-key rejection.
- `AddressedMacPort.admit` now counts authentication/decryption `ValueError` as malformed input rather than allowing it to escape or deliver a packet.
- This closes the software TDD MAC/PHY endpoint binding gap. It does not convert the reference TDD scheduler into a physical UHD timed transport.


## UHD hardware-time transport binding — 2027-01-01

- `UHDBackend` now exposes hardware time, external 10 MHz/PPS source selection,
  reference-lock polling, next-PPS time reset, timed TX metadata and finite
  timed RX commands.
- `RadioSession` exposes hardware time and timed TX/RX calls.
- `UhdBurstTransport` provides timed hardware TX/RX with explicit device-time
  timestamps.
- `UhdTddRadioEndpoint` connects the secure-capable TDD MAC/PHY port to that
  transport. It uses the USRP hardware clock for scheduling and fails closed
  if external reference lock is absent.
- Software fake-backend tests cover the scheduled endpoint and external
  reference-lock gate. No RF hardware was used in those tests.
