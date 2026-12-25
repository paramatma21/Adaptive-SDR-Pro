# Development standards

Develop and simulate on the personal laptop. Use asdr-sdr for SDR and multimedia; asdr-ai for GPU training. Preserve base Radioconda. Laptop 2 is for actual two-node testing only.

Work on develop. Pull with --ff-only. Test before committing. Do not commit secrets, raw IQ, large datasets or generated model weights. Record software versions, random seeds, configuration and measured results. Keep hardware tests opt-in; imports and ordinary tests must not transmit RF.

Run `python -m pytest` from the repository root. Add deterministic unit tests, integration tests and regression tests as implementations arrive. Report failures explicitly. Preserve the academic repository and historical backup.
