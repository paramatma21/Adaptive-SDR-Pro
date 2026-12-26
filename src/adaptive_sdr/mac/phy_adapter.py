"""Simulation-only implementation of the Phase 9.1 MAC/PHY boundary."""
from __future__ import annotations

import math
import numpy as np

from adaptive_sdr.mac.architecture import (
    MacLimits, PhyRxIndication, PhyTxRequest, _sample_rate, _timestamp)
from adaptive_sdr.phy.backend_transceiver import BackendReceiver, BackendTransmitter


class ReferencePhyPort:
    """Reuse resident Phase 7 OFDM transmitter/receiver, never open UHD.

    A port has one fixed sample rate and the existing 64 FFT/16 CP format.
    All modulation/coding choices are per-PDU and use the native FEC rate.
    Caller owns an IQ buffer; encoding does not imply that it was sent.
    """

    def __init__(self, limits: MacLimits | None = None,
                 sample_rate_hz: float = 4e6, backend: str = "cpu"):
        if limits is not None and not isinstance(limits, MacLimits):
            raise ValueError("expected MAC limits")
        _sample_rate(sample_rate_hz)
        if backend not in ("cpu", "cuda"):
            raise ValueError("invalid PHY backend")
        self.limits = limits if limits is not None else MacLimits()
        self.sample_rate_hz = float(sample_rate_hz)
        self.backend = backend
        self._tx = BackendTransmitter(fft_size=64, cp_length=16, backend=backend)
        self._rx = BackendReceiver(fft_size=64, cp_length=16,
                                   sample_rate=self.sample_rate_hz, backend=backend)

    def encode(self, request: PhyTxRequest) -> np.ndarray:
        if not isinstance(request, PhyTxRequest):
            raise ValueError("expected PHY transmit request")
        self.limits.check_pdu(request.payload)
        if request.sample_rate_hz != self.sample_rate_hz:
            raise ValueError("PHY sample rate mismatch")
        return self._tx.encode(request.payload, modulation=request.modulation,
                               coding=request.coding,
                               sequence=request.phy_sequence).ravel()

    def receive(self, iq: np.ndarray, noise_variance: float,
                received_ns: int) -> tuple[PhyRxIndication, ...]:
        _timestamp(received_ns, "receive timestamp")
        if (isinstance(noise_variance, bool) or
                not isinstance(noise_variance, (int, float)) or
                not math.isfinite(noise_variance) or noise_variance <= 0):
            raise ValueError("invalid decoder noise variance")
        x = np.asarray(iq)
        if x.ndim != 1 or x.dtype.kind not in "biufc" or not np.isfinite(x).all():
            raise ValueError("expected finite one-dimensional IQ")
        if not x.size:
            return ()
        frames = self._rx.receive(x, noise_variance)
        return tuple(PhyRxIndication(frame.header, frame.payload, received_ns,
                                     frame.index, frame.cfo_hz)
                     for frame in frames
                     if 0 < len(frame.payload) <= self.limits.max_pdu_bytes)
