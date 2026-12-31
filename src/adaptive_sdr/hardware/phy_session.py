"""Explicit higher-order OFDM PHY integration over bounded radio sessions.

The adapter connects the framed OFDM transmitter/receiver to persistent
RadioSession objects. Constructing it never opens a radio; RF transmission
occurs only when transmit() is called.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from threading import RLock

import numpy as np

from adaptive_sdr.phy.advanced_ofdm_rx import AdvancedOFDMReceiver
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter


@dataclass(frozen=True, slots=True)
class RadioPHYTransmission:
    """Metadata describing the exact IQ frame submitted to the radio."""

    sample_count: int
    padded_sample_count: int
    modulation: str
    coding: str
    sequence: int
    peak_scale: float


class HigherOrderRadioPHY:
    """Bridge framed OFDM IQ to one or two single-channel RadioSessions.

    Pass one shared session for half-duplex TDD, or separate TX and RX
    sessions for a two-radio link. The last TX block is zero-padded to a full
    session block; sample_count excludes that padding and is the RX capture
    length. Short TX writes and partial RX reads are handled without dropping
    or duplicating samples.
    """

    def __init__(
        self,
        session=None,
        transmitter: AdvancedOFDMTransmitter | None = None,
        receiver: AdvancedOFDMReceiver | None = None,
        *,
        tx_session=None,
        rx_session=None,
        block_samples: int = 4096,
        target_peak: float = 0.7,
        max_no_progress: int = 8,
    ):
        if session is not None:
            if tx_session is not None or rx_session is not None:
                raise ValueError("use either session or tx_session/rx_session")
            tx_session = rx_session = session
        if tx_session is None and rx_session is None:
            raise ValueError("at least one RadioSession is required")
        tx_session = tx_session if tx_session is not None else rx_session
        rx_session = rx_session if rx_session is not None else tx_session

        for name, radio in (("TX", tx_session), ("RX", rx_session)):
            if (not hasattr(radio, "config") or not hasattr(radio, "max_block") or
                    len(radio.config.channels) != 1):
                raise ValueError(f"{name} requires a configured single-channel RadioSession")
        if type(block_samples) is not int or block_samples < 1:
            raise ValueError("block_samples must be a positive integer")
        if block_samples > min(tx_session.max_block, rx_session.max_block):
            raise ValueError("block_samples exceeds a RadioSession block limit")
        if not math.isclose(
            tx_session.config.sample_rate, rx_session.config.sample_rate,
            rel_tol=0.0, abs_tol=1e-6,
        ):
            raise ValueError("TX and RX radio sample rates do not match")
        if not math.isfinite(target_peak) or not 0 < target_peak <= 0.95:
            raise ValueError("target_peak must be in (0, 0.95]")
        if type(max_no_progress) is not int or max_no_progress < 1:
            raise ValueError("max_no_progress must be positive")

        self.tx_session = tx_session
        self.rx_session = rx_session
        # Compatibility alias for the common single-session TDD arrangement.
        self.session = tx_session if tx_session is rx_session else None
        self.transmitter = transmitter or AdvancedOFDMTransmitter()
        self.receiver = receiver or AdvancedOFDMReceiver(
            self.transmitter.fft_size,
            self.transmitter.cp_length,
            sample_rate=rx_session.config.sample_rate,
        )
        if (self.receiver.fft_size != self.transmitter.fft_size or
                self.receiver.cp_length != self.transmitter.cp_length):
            raise ValueError("TX and RX OFDM parameters do not match")
        if not math.isclose(
            self.receiver.sync.sample_rate,
            rx_session.config.sample_rate,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError("RX PHY and radio sample rates do not match")

        self.block_samples = block_samples
        self.target_peak = float(target_peak)
        self.max_no_progress = max_no_progress
        self._tx_lock = RLock()
        self._rx_lock = RLock()

    def transmit(
        self,
        payload: bytes,
        modulation: str = "16QAM",
        coding: str = "ldpc",
        *,
        sequence: int = 0,
        target_rate: float | None = None,
    ) -> RadioPHYTransmission:
        """Encode and explicitly transmit one framed IQ payload."""
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        waveform = np.asarray(
            self.transmitter.encode(
                payload,
                modulation=modulation,
                coding=coding,
                target_rate=target_rate,
                sequence=sequence,
            ),
            dtype=np.complex128,
        ).ravel()
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("transmitter produced invalid IQ")
        peak = float(np.max(np.abs(waveform)))
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError("transmitter produced zero-power IQ")
        scale = min(1.0, self.target_peak / peak)
        waveform = np.asarray(waveform * scale, dtype=np.complex64)
        sample_count = int(waveform.size)
        padded_count = ((sample_count + self.block_samples - 1) //
                        self.block_samples) * self.block_samples

        with self._tx_lock:
            started = False
            try:
                self.tx_session.start_tx()
                started = True
                for offset in range(0, padded_count, self.block_samples):
                    block = np.zeros(self.block_samples, dtype=np.complex64)
                    available = waveform[offset:min(offset + self.block_samples, sample_count)]
                    if available.size:
                        block[:available.size] = available
                    sent = 0
                    stalls = 0
                    while sent < self.block_samples:
                        view = block[sent:].reshape(1, -1)
                        count = self.tx_session.send(view)
                        if (isinstance(count, bool) or not isinstance(count, (int, np.integer))
                                or count < 0 or count > view.shape[1]):
                            raise RuntimeError("radio returned an invalid TX sample count")
                        if count == 0:
                            stalls += 1
                            if stalls >= self.max_no_progress:
                                raise TimeoutError("radio TX made no progress")
                            continue
                        sent += int(count)
                        stalls = 0
            finally:
                if started:
                    self.tx_session.stop_tx()

        return RadioPHYTransmission(
            sample_count=sample_count,
            padded_sample_count=padded_count,
            modulation=modulation,
            coding=coding,
            sequence=sequence,
            peak_scale=scale,
        )

    def capture(self, sample_count: int) -> np.ndarray:
        """Capture a known frame-sized IQ window using bounded RX blocks."""
        if type(sample_count) is not int or sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        block_count = (sample_count + self.block_samples - 1) // self.block_samples
        captured = np.empty(block_count * self.block_samples, dtype=np.complex64)

        with self._rx_lock:
            started = False
            try:
                self.rx_session.start_rx()
                started = True
                for block_index in range(block_count):
                    offset = block_index * self.block_samples
                    filled = 0
                    stalls = 0
                    while filled < self.block_samples:
                        part = self.rx_session.receive(self.block_samples - filled)
                        if (not isinstance(part, np.ndarray) or part.ndim != 2 or
                                part.shape[0] != 1 or part.shape[1] > self.block_samples - filled):
                            raise RuntimeError("radio returned an invalid RX channel shape")
                        if part.shape[1] == 0:
                            stalls += 1
                            if stalls >= self.max_no_progress:
                                raise TimeoutError("radio RX made no progress")
                            continue
                        if not np.isfinite(part).all():
                            raise RuntimeError("radio returned nonfinite RX samples")
                        end = filled + part.shape[1]
                        captured[offset + filled:offset + end] = part[0]
                        filled = end
                        stalls = 0
            finally:
                if started:
                    self.rx_session.stop_rx()

        return captured[:sample_count].copy()

    def receive(self, sample_count: int, noise_variance: float = 0.01):
        """Capture and decode frames from an explicitly requested RX window."""
        if (isinstance(noise_variance, bool) or
                not isinstance(noise_variance, (int, float)) or
                not math.isfinite(noise_variance) or noise_variance <= 0):
            raise ValueError("noise_variance must be positive and finite")
        iq = self.capture(sample_count)
        return tuple(self.receiver.receive(iq, float(noise_variance)))
