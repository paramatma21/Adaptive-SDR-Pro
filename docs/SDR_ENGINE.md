# SDR engine — Phase 3 baseline and current-status note

This document preserves the **initial Phase 3 engine design snapshot**. Its description of finite RX commands, TX bursts, serialized session calls, and missing worker/streaming features refers to the implementation state when this document was first written. Those statements must not be read as the current repository-wide project status or as a list of work still outstanding.

The project roadmap now records Phases 0–8, 9, and 10 as software-complete. Later phases extend the initial SDR and multimedia foundations. The current implementation and test suite in `src/` and `tests/` are authoritative; this historical Phase 3 note is not a substitute for reviewing the current code.

## Original Phase 3 baseline

The initial engine introduced persistent device and streamer objects, explicit configuration, bounded IQ blocks, and a simulated loopback backend. Its documented default sample rate was 4 MS/s. The initial UHD adapter used finite RX commands and TX bursts on persistent streamers, with serialized session calls. The simulator was a block loopback, not an RF channel model.

## Hardware safety and validation boundary

Imports and ordinary software tests must not open or transmit through a USRP. UHD transmission must remain explicitly opt-in and use authorized frequencies, power, and suitable RF connections. Software simulation or unit-test success does not establish B210 hardware or over-the-air qualification.

Two-USRP B210 hardware validation is intentionally deferred until the software phases in [the project roadmap](../ROADMAP.md) are complete.

## Related documentation

- [Architecture](ARCHITECTURE.md)
- [Development standards](DEVELOPMENT.md)
- [Phase 9 final cumulative MAC software validation](phase9_final_validation.md)
- [Phase 10 multimedia architecture](phase10_multimedia_architecture.md)
- [Project roadmap](../ROADMAP.md)

Run the current software suite from the repository root with the project source on `PYTHONPATH`, using the environment instructions in [Development](DEVELOPMENT.md).