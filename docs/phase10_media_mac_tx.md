# Phase 10.23 — Timed Multimedia MAC TX Lease Dispatch

## Purpose

`MediaMacTxDispatcher` drives the already admitted shared MAC queue through
its normal QoS, adaptive-profile, and TDD reservation path. It provides the
application-to-PHY transport boundary without opening a radio device.

## Lease lifecycle

1. `prepare(phy_sequence, now_ns)` calls the existing
   `VoiceTransmitter.prepare_next()`, which maintains PTT state and obtains
   one normal shared-queue TX lease.
2. The caller schedules `execute(lease, actual_start_ns, transmit)` for the
   exact TDD reservation start.
3. `execute` performs the mandatory `VoiceTransmitter.eligible()` check for
   every stream. Voice packets additionally require the active PTT token,
   deadline and recorded voice admission.
4. Only after eligibility succeeds does the synchronous PHY callback receive
   the lease. The callback owns actual hardware submission and returns a
   `PhyTxResult` after local transport completion.
5. The dispatcher reports that result through `VoiceTransmitter.complete()`,
   releasing the shared queue lease and updating voice accounting.

## Failure behavior

- Off-slot execution is rejected without consuming the prepared lease.
- A failed final eligibility check is completed as a local failed TX and the
  callback is never invoked.
- A PHY-reported failure is recorded as a failed local transmission.
- A callback exception or invalid result is converted into a failed local
  transmission so the active queue lease is not left stuck.
- A local TX success is not peer delivery or an application-level ACK.

## Boundaries

- The callback must synchronously perform or await the actual timed send and
  return the real local transport result.
- The dispatcher does not sleep until the TDD slot; the caller owns scheduling
  at the reservation start.
- The dispatcher does not implement UHD/USRP device control, IQ streaming,
  radio synchronization, RF reception, or application playback.
- No camera, audio device, USRP, or RF hardware is opened in this phase.
