# Phase 10.25 — Coordinated Multimedia Transmit Session

## Purpose

This phase adds one sender-side application owner across the existing
capture-to-codec and MAC submission layers. One service call consumes the
latest coordinated audio/video capture batch, encodes available tracks,
packetizes them into bounded MAC SDUs, and submits them through the existing
PTT-aware shared MAC queue.

## Lifecycle and data path

1. `start()` starts the existing `MediaEncodingSession`, which owns the
   shared capture timeline, audio/video sources, and Opus/H.264 encoders.
2. `service()` obtains one encoded media batch and passes it to
   `MediaMacSubmissionCoordinator.submit()`. The returned result retains
   encoded frames, per-SDU admission outcomes, and the service timestamp.
3. `prepare_next()` delegates maintenance and shared-queue lease preparation
   to the existing MAC coordinator.
4. `eligible()` delegates the mandatory final PTT/deadline check. The caller
   must perform this immediately before timed PHY submission.
5. `complete()` reports the actual local PHY transport result to release the
   lease. Local transport success is not proof of peer delivery or ACK.
6. `close()` closes the owned encoding/capture session. Lifecycle is
   single-use, and service/lease preparation use one nondecreasing sender
   monotonic clock.

## Ownership boundary

The wrapper does not bypass PTT admission, create a second MAC queue, change
the existing audio/video wire formats, or implement PHY transmission. The
application remains responsible for calling `eligible()` immediately before
timed IQ submission and then `complete()` with the local transport result.
The wrapper does not open a USRP, transmit IQ, receive peer traffic, or create
a GUI.

Codec-drain output has no live capture timestamp in the current encoding
contract and is not automatically packetized by this service path. The
existing `MediaEncodingSession.flush()` remains an explicit separate
operation; no synthetic timestamp is introduced.

## Validation

Deterministic tests cover the complete capture/encode/packetize/MAC-admission
handoff, empty capture batches, prepared-lease delegation, monotonic-clock
enforcement, encoder failure, and single-use cleanup. Tests use simulated
capture/codec adapters and the existing MAC/PTT test setup. No physical media
device, USRP, RF, or hardware transmission is opened.
