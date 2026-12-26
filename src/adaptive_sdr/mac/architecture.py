"""Phase 9.1: common MAC/application and MAC/PHY contracts.

These are local immutable service objects, not an on-air MAC header.
Addressing, sequence windows, connection state, scheduling, and ARQ
are separate milestones. All timestamps use the local monotonic clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol, TYPE_CHECKING

from adaptive_sdr.phy.advanced_frame import FrameHeader, MAX_PAYLOAD
from adaptive_sdr.phy.transceiver_config import CODINGS, MODULATIONS

if TYPE_CHECKING:
    import numpy as np

UINT32_MAX = 2**32-1
UINT64_MAX = 2**64-1


def _uint(value, maximum, name):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"invalid {name}")


def _timestamp(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {name}")


def _bytes(value):
    if not isinstance(value, bytes) or not value:
        raise ValueError("nonempty immutable bytes required")


def _sample_rate(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("invalid sample rate in Hz")


class DeliveryPolicy(str, Enum):
    RELIABLE = "reliable"
    BEST_EFFORT = "best_effort"


class SubmissionState(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DELIVERED = "delivered"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ServiceRequest:
    """An application SDU; request_id is a local correlation ID, not a wire ID."""
    request_id: int
    stream_id: int
    payload: bytes
    policy: DeliveryPolicy
    submitted_ns: int

    def __post_init__(self):
        _uint(self.request_id, UINT64_MAX, "local request ID")
        _uint(self.stream_id, UINT32_MAX, "stream ID")
        _bytes(self.payload)
        _timestamp(self.submitted_ns, "submission timestamp")
        if not isinstance(self.policy, DeliveryPolicy):
            raise ValueError("invalid delivery policy")


@dataclass(frozen=True, slots=True)
class ServiceIndication:
    """A reassembled, validated inbound application SDU (future MAC output)."""
    stream_id: int
    payload: bytes
    received_ns: int

    def __post_init__(self):
        _uint(self.stream_id, UINT32_MAX, "stream ID")
        _bytes(self.payload)
        _timestamp(self.received_ns, "receive timestamp")


@dataclass(frozen=True, slots=True)
class ServiceStatus:
    """Application-visible state; encoding IQ alone never implies delivery."""
    request_id: int
    state: SubmissionState
    observed_ns: int
    reason: str = ""

    def __post_init__(self):
        _uint(self.request_id, UINT64_MAX, "local request ID")
        _timestamp(self.observed_ns, "status timestamp")
        if not isinstance(self.state, SubmissionState) or not isinstance(self.reason, str):
            raise ValueError("invalid submission status")
        if self.state in (SubmissionState.REJECTED, SubmissionState.FAILED) and not self.reason.strip():
            raise ValueError("rejection or failure requires a reason")


@dataclass(frozen=True, slots=True)
class MacLimits:
    """Configurable local admission limits, not negotiated wire parameters."""
    max_sdu_bytes: int = 1_048_576
    max_pdu_bytes: int = 1024

    def __post_init__(self):
        if type(self.max_sdu_bytes) is not int or self.max_sdu_bytes < 1:
            raise ValueError("invalid SDU byte limit")
        if type(self.max_pdu_bytes) is not int or not 1 <= self.max_pdu_bytes <= MAX_PAYLOAD:
            raise ValueError("invalid PDU byte limit")

    def check_request(self, request: ServiceRequest) -> None:
        if not isinstance(request, ServiceRequest):
            raise ValueError("expected a service request")
        if len(request.payload) > self.max_sdu_bytes:
            raise ValueError("service payload exceeds SDU limit")

    def check_pdu(self, payload: bytes) -> None:
        _bytes(payload)
        if len(payload) > self.max_pdu_bytes:
            raise ValueError("frame payload exceeds PDU limit")


@dataclass(frozen=True, slots=True)
class PhyTxRequest:
    """One opaque MAC PDU for the existing OFDM PHY; native FEC rate.

    phy_sequence is the existing PHY frame sequence, not the future MAC
    packet sequence. The MAC must not infer delivery from encoding.
    """
    payload: bytes
    phy_sequence: int
    modulation: str
    coding: str
    sample_rate_hz: float

    def __post_init__(self):
        _bytes(self.payload)
        if len(self.payload) > MAX_PAYLOAD:
            raise ValueError("payload exceeds PHY frame limit")
        _uint(self.phy_sequence, UINT32_MAX, "PHY sequence")
        if not isinstance(self.modulation, str) or self.modulation not in MODULATIONS:
            raise ValueError("invalid PHY modulation")
        if not isinstance(self.coding, str) or self.coding not in CODINGS:
            raise ValueError("invalid PHY coding")
        _sample_rate(self.sample_rate_hz)


@dataclass(frozen=True, slots=True)
class PhyTxResult:
    """Local transport completion, distinct from a peer ACK or delivery.

    The future transport reports success/failure after a requested send;
    the reference encoder does not generate this event.
    """
    phy_sequence: int
    transmitted: bool
    observed_ns: int
    reason: str = ""

    def __post_init__(self):
        _uint(self.phy_sequence, UINT32_MAX, "PHY sequence")
        _timestamp(self.observed_ns, "transport result timestamp")
        if type(self.transmitted) is not bool or not isinstance(self.reason, str):
            raise ValueError("invalid transport result")
        if not self.transmitted and not self.reason.strip():
            raise ValueError("failed transmission requires a reason")


@dataclass(frozen=True, slots=True)
class PhyRxIndication:
    """A decoded PHY frame with local receive metadata.

    The adapter produces this only from the existing CRC-checked decoder.
    PHY CRC integrity is not MAC session validation or authentication.
    """
    header: FrameHeader
    payload: bytes
    received_ns: int
    start_sample: int
    cfo_hz: float

    def __post_init__(self):
        if not isinstance(self.header, FrameHeader) or self.header.waveform != "ofdm":
            raise ValueError("expected OFDM frame header")
        _bytes(self.payload)
        if len(self.payload) != self.header.payload_length:
            raise ValueError("decoded payload length mismatch")
        _timestamp(self.received_ns, "receive timestamp")
        _timestamp(self.start_sample, "start sample")
        if not isinstance(self.cfo_hz, (int, float)) or not math.isfinite(self.cfo_hz):
            raise ValueError("invalid carrier offset in Hz")


class PhyPort(Protocol):
    """Baseband interface; encoding is distinct from sending through hardware."""

    def encode(self, request: PhyTxRequest) -> np.ndarray: ...

    def receive(self, iq: np.ndarray, noise_variance: float,
                received_ns: int) -> tuple[PhyRxIndication, ...]: ...


class MacService(Protocol):
    """Interface for the future stateful MAC endpoint.

    The application submits SDUs. A scheduler later supplies opaque PDUs
    for PHY encoding; CRC-validated received PDUs enter the MAC receive
    path. Application delivery status is obtained separately. This contract
    implements neither a queue nor wire protocol.
    """

    def submit(self, request: ServiceRequest) -> ServiceStatus: ...

    def poll_tx(self, now_ns: int) -> PhyTxRequest | None: ...

    def on_transmit_result(self, result: PhyTxResult) -> None: ...

    def on_receive(self, indication: PhyRxIndication) -> tuple[ServiceIndication, ...]: ...

    def poll_status(self) -> tuple[ServiceStatus, ...]: ...
