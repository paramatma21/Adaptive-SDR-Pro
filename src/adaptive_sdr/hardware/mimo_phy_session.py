"""2x2 MIMO PHY bridge for the existing two-channel RadioSession API.

This layer connects the 2x2 baseband algorithms to channel-major UHD
sessions. It performs no implicit radio opening or RF operation: callers
must provide already configured TX/RX sessions and explicitly call methods.
"""
from __future__ import annotations

import math
from threading import RLock

import numpy as np

from adaptive_sdr.phy.mimo import (
    align_channels,
    alamouti_decode,
    alamouti_encode,
    bit_error_rate,
    calibrate_channels,
    equalize_mmse,
    equalize_zf,
    estimate_channel_ls,
    packet_error_rate,
    spatial_multiplex,
    throughput_bps,
)


class MIMORadioPHY:
    """Bridge two-channel RadioSession objects to 2x2 MIMO baseband blocks.

    TX and RX sessions must each be configured with channels=(0, 1).
    The class supports spatial multiplexing and Alamouti diversity. Channel
    estimation is flat-fading LS over caller-supplied orthogonal pilots.
    Timing/CFO acquisition, frequency-selective OFDM channel estimation,
    clock-reference wiring and RF calibration are outside this class.
    """

    def __init__(self, tx_session, rx_session, *, block_samples=4096,
                 max_no_progress=8):
        for label, session in (("TX", tx_session), ("RX", rx_session)):
            if (not hasattr(session, "config") or
                    tuple(session.config.channels) != (0, 1) or
                    not hasattr(session, "max_block")):
                raise ValueError(f"{label} session must be configured for B210 channels (0, 1)")
        if type(block_samples) is not int or block_samples < 1:
            raise ValueError("block_samples must be a positive integer")
        if block_samples > min(tx_session.max_block, rx_session.max_block):
            raise ValueError("block_samples exceeds a session block limit")
        if not math.isclose(tx_session.config.sample_rate, rx_session.config.sample_rate,
                            rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("TX and RX sample rates must match")
        if type(max_no_progress) is not int or max_no_progress < 1:
            raise ValueError("max_no_progress must be positive")
        self.tx_session = tx_session
        self.rx_session = rx_session
        self.block_samples = block_samples
        self.max_no_progress = max_no_progress
        self._tx_lock = RLock()
        self._rx_lock = RLock()

    @staticmethod
    def _streams(value, name):
        x = np.asarray(value, dtype=np.complex64)
        if x.ndim != 2 or x.shape[0] != 2 or x.shape[1] < 1:
            raise ValueError(f"{name} must have shape (2, N), N >= 1")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} contains nonfinite IQ")
        return np.ascontiguousarray(x)

    def transmit(self, streams):
        """Transmit two simultaneous spatial streams as channel-major IQ."""
        x = self._streams(streams, "TX streams")
        total = x.shape[1]
        sent_total = 0
        with self._tx_lock:
            started = False
            try:
                self.tx_session.start_tx()
                started = True
                while sent_total < total:
                    end = min(total, sent_total + self.block_samples)
                    block = x[:, sent_total:end]
                    offset = 0
                    stalls = 0
                    while offset < block.shape[1]:
                        count = self.tx_session.send(block[:, offset:])
                        if (isinstance(count, bool) or
                                not isinstance(count, (int, np.integer)) or
                                count < 0 or count > block.shape[1] - offset):
                            raise RuntimeError("invalid TX sample count")
                        if count == 0:
                            stalls += 1
                            if stalls >= self.max_no_progress:
                                raise TimeoutError("MIMO TX made no progress")
                            continue
                        offset += int(count)
                        stalls = 0
                    sent_total += block.shape[1]
            finally:
                if started:
                    self.tx_session.stop_tx()
        return sent_total

    def capture(self, sample_count):
        """Capture both RX channels, preserving partial-read and timeout checks."""
        if type(sample_count) is not int or sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        captured = np.empty((2, sample_count), dtype=np.complex64)
        with self._rx_lock:
            started = False
            try:
                self.rx_session.start_rx()
                started = True
                offset = 0
                stalls = 0
                while offset < sample_count:
                    count = min(self.block_samples, sample_count - offset)
                    part = self.rx_session.receive(count)
                    if (not isinstance(part, np.ndarray) or part.ndim != 2 or
                            part.shape[0] != 2 or part.shape[1] > count):
                        raise RuntimeError("invalid two-channel RX block")
                    if part.shape[1] == 0:
                        stalls += 1
                        if stalls >= self.max_no_progress:
                            raise TimeoutError("MIMO RX made no progress")
                        continue
                    if not np.isfinite(part).all():
                        raise RuntimeError("nonfinite MIMO RX samples")
                    captured[:, offset:offset + part.shape[1]] = part
                    offset += part.shape[1]
                    stalls = 0
            finally:
                if started:
                    self.rx_session.stop_rx()
        return captured

    def estimate_channel(self, transmitted_pilots, received_pilots):
        return estimate_channel_ls(transmitted_pilots, received_pilots)

    def detect(self, received, channel, *, method="mmse", noise_variance=0.01):
        y = self._streams(received, "received streams")
        if method == "zf":
            return equalize_zf(y, channel)
        if method == "mmse":
            return equalize_mmse(y, channel, noise_variance)
        raise ValueError("method must be 'zf' or 'mmse'")

    def transmit_diversity(self, symbols):
        return self.transmit(alamouti_encode(symbols))

    def decode_diversity(self, received, channel):
        return alamouti_decode(self._streams(received, "received diversity block"), channel)

    @staticmethod
    def align(received, offsets):
        return align_channels(received, offsets)

    @staticmethod
    def calibrate(received, reference):
        return calibrate_channels(received, reference)

    @staticmethod
    def spatial_channel(transmitted, channel):
        return spatial_multiplex(transmitted, channel)

    @staticmethod
    def measure_throughput(delivered_bits, elapsed_seconds):
        return throughput_bps(delivered_bits, elapsed_seconds)

    @staticmethod
    def measure_ber(transmitted_bits, received_bits):
        return bit_error_rate(transmitted_bits, received_bits)

    @staticmethod
    def measure_per(transmitted_packets, lost_packets):
        return packet_error_rate(transmitted_packets, lost_packets)
