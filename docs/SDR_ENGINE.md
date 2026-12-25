# Phase 3 initial engine

Persistent device and streamer objects, explicit configuration, bounded IQ blocks and a simulated loopback backend. Default sample rate is 4 MS/s. The initial UHD adapter uses finite RX commands and TX bursts on persistent streamers, not continuous streaming yet. Session calls are serialized; dedicated workers, continuous RX/TX lifecycle, asynchronous UHD TX error telemetry, actual rate readback, per-direction settings, and performance benchmarks remain pending. The simulator is a block loopback, not an RF channel model.

No hardware is opened by imports or tests. Explicit serial and allow_tx are required for UHD TX; use only authorized frequencies, power and suitable antennas/attenuation. Hardware adapter is not yet validated on a B210.

Run python -m pytest from the repository root in asdr-sdr or asdr-ai.
