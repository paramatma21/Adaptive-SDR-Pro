# Phase 17.7 — SDR buffer optimization

## Implementation

The TX StreamPump previously allocated a fresh NumPy array for every
submitted IQ block by calling `x.copy()`. It now allocates a fixed pool of
`capacity + 1` channel-major complex64 blocks when a TX pump is constructed:
one block can be in flight in the worker while up to `capacity` blocks wait
in the bounded submission queue.

Submission copies caller data into a free pool slot using `numpy.copyto`.
The worker returns the slot to the pool after transmission, including when a
send fails or the pump is stopped. This preserves copy-on-submit ownership:
callers may safely reuse or modify their input array after `submit` returns.
When all pool slots are occupied, submission raises the same queue-full
backpressure signal rather than allocating another buffer. RX pump behavior
is unchanged.

## Validation

Focused tests verify fixed pool size, repeated buffer reuse, caller-buffer
ownership, exact sample delivery and the absence of TX pool allocations for
RX pumps. Run:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python -m pytest -v tests/test_phase17_sdr_buffers.py tests/test_stream_pump.py tests/test_stream_lifecycle.py tests/test_radio_worker.py
```

Then run the software stream-pump benchmark:

```powershell
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" run -n asdr-sdr python benchmarks/stream_pump.py --channels 1 --block 65536 --batches 5
```

Validation remains pending until tests and benchmark results are reported.
The benchmark uses the simulated backend and is not sustained RF throughput.

## Scope

This change reduces repeated TX block allocations in StreamPump. It does not
change UHD device buffer configuration or claim B210 hardware throughput,
latency or memory improvements.
