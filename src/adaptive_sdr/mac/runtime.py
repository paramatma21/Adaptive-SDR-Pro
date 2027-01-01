"""Production MAC session runtime shared by software and UHD TDD transports.

This module extracts the stateful session pipeline used by the full-stack
simulation into a reusable endpoint: connection-bound ARQ, quality feedback,
receiver capacity feedback, QoS scheduling, and application delivery.
The runtime never treats local TX completion as peer delivery.
"""
from __future__ import annotations

from dataclasses import dataclass

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.adaptive_profile import AdaptiveProfileTransmitter
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import (
    DeliveryPolicy, MacLimits, PhyTxResult, ServiceRequest, UINT64_MAX,
)
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint, is_quality_feedback
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionState
from adaptive_sdr.mac.flow_control import FlowController, is_credit_feedback
from adaptive_sdr.mac.feedback import FeedbackDisposition
from adaptive_sdr.mac.health import ConnectionHealthMonitor, HealthConfig
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.qos import QoSConfig, PrioritizedTransmissionQueue, TrafficClass
from adaptive_sdr.multimedia.architecture import MediaRoute
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.mac.transmission_queue import TxItem
from adaptive_sdr.mac.tdd import TddScheduledPort


@dataclass(frozen=True, slots=True)
class MacRuntimeSnapshot:
    active: bool
    local_address: int
    peer_address: int
    queued_packets: int
    pending_reliable_packets: int
    delivered_messages: int
    received_messages: int
    rejected_packets: int
    arq: object
    flow: object
    quality: object
    health: object
    transmitter: object


class MacNodeRuntime:
    """One established peer session's complete MAC scheduling pipeline.

    Create only after ConnectionEndpoint.session is established and the
    supplied TDD port is bound to that exact peer/role. Call poll() regularly,
    submit() from application producers, receive() for decoded peer bursts,
    and use prepare_next()/complete() around the physical transport.
    """

    def __init__(
        self,
        connection: ConnectionEndpoint,
        port: TddScheduledPort,
        model: CompactModel,
        *,
        bitmap_config: BitmapAckConfig | None = None,
        window_config: SlidingWindowConfig | None = None,
        qos: QoSConfig | None = None,
        health_config: HealthConfig | None = None,
    ) -> None:
        if not isinstance(connection, ConnectionEndpoint) or connection.session is None:
            raise ValueError("MAC runtime requires an established connection")
        if not isinstance(port, TddScheduledPort):
            raise ValueError("expected a TDD scheduled port")
        if (port.local_address != connection.local_address
                or port.peer_address != connection.peer_address
                or port.scheduler.role != connection.role):
            raise ValueError("TDD port does not match the established connection")
        if not isinstance(model, CompactModel):
            raise ValueError("expected a trained compact ACM model")
        self.connection, self.port = connection, port
        self.arq = AdaptiveTimeoutEndpoint(
            connection,
            bitmap_config=bitmap_config or BitmapAckConfig(64, 4, 5_000_000),
            window_config=window_config or SlidingWindowConfig(8),
        )
        self.quality = ChannelFeedbackEndpoint(connection)
        self.transmitter = AdaptiveProfileTransmitter(self.quality, port, model)
        self.queue = PrioritizedTransmissionQueue(
            self.transmitter, self.arq,
            qos=qos or QoSConfig(stream_classes=(
                (MediaRoute.AUDIO.stream_id, TrafficClass.VOICE),
                (MediaRoute.VIDEO.stream_id, TrafficClass.VIDEO),
                (MediaRoute.CONTROL.stream_id, TrafficClass.INTERACTIVE),
                (4, TrafficClass.INTERACTIVE),
            )),
        )
        self.flow = FlowController(self.queue)
        self.health = ConnectionHealthMonitor(
            connection, health_config or HealthConfig(100_000_000, 80_000_000, 3)
        )
        self._delivered: dict[int, object] = {}
        self._received: dict[int, object] = {}
        self._rejected_packets = 0
        self._last_arq_feedback_ns = None
        self._voice_transmitter = None
        self._closed = False

    @staticmethod
    def _enqueue_result(result) -> None:
        if not result.accepted:
            raise BufferError("MAC control/recovery batch was backpressured")

    def _enqueue(self, packets, now_ns: int) -> None:
        items = tuple(TxItem(packet) for packet in packets)
        if items:
            self._enqueue_result(self.queue.enqueue(items, now_ns))

    def poll(self, now_ns: int) -> None:
        """Advance timers and enqueue retries, heartbeat, credits and feedback."""
        self._require_active()
        if not self.flow.flush_staged(now_ns):
            raise BufferError("staged application SDU remains backpressured")
        self._enqueue_result(self.queue.enqueue_update(self.arq.poll(now_ns), now_ns))
        heartbeat = self.health.poll(now_ns)
        if heartbeat is not None:
            self._enqueue((heartbeat,), now_ns)
        credit = self.flow.poll_credit(now_ns)
        if credit is not None:
            self._enqueue((credit,), now_ns)
        report = self.quality.poll(now_ns)
        if report is not None:
            self._enqueue((report,), now_ns)

    def submit(self, request: ServiceRequest, now_ns: int):
        """Submit an SDU through bounded flow admission, fragmentation and ARQ."""
        self._require_active()
        if not isinstance(request, ServiceRequest):
            raise ValueError("expected an application ServiceRequest")
        if request.submitted_ns > now_ns:
            raise ValueError("application request timestamp is in the future")
        result = self.flow.submit(request, now_ns)
        if not result.accepted and result.disposition.value in ("closed", "too_large"):
            raise ValueError("application SDU rejected: " + result.disposition.value)
        return result

    def receive(self, result, iq, now_ns: int) -> tuple[object, ...]:
        """Process a decoded TDD burst and return newly delivered SDUs."""
        self._require_active()
        self.quality.observe_rx(self.port, result, iq, now_ns)
        delivered = []
        for item in result.accepted:
            packet = item.packet
            if packet.kind == PacketKind.DATA:
                received = self.arq.on_data(packet, now_ns)
                self._enqueue(received.data.feedback, now_ns)
                message = received.data.received.message
                if message is not None:
                    if message.message_id in self._received:
                        self._rejected_packets += 1
                        continue
                    self._received[message.message_id] = message.indication
                    delivered.append(message.indication)
            elif is_credit_feedback(packet):
                self.flow.on_credit(packet, now_ns)
            elif is_quality_feedback(packet):
                self.quality.on_feedback(packet, now_ns)
            elif packet.payload.startswith(b"AHLT"):
                reply = self.health.on_packet(packet, now_ns)
                if reply is not None:
                    self._enqueue((reply,), now_ns)
            elif packet.payload.startswith(b"ACON"):
                # Connection control is accepted only while the connection
                # endpoint is still negotiating; an established session does
                # not silently replace its peer/session.
                if self.connection.state != ConnectionState.ESTABLISHED:
                    reply = self.connection.on_packet(packet, now_ns)
                    if reply is not None:
                        self._enqueue((reply,), now_ns)
                else:
                    self._rejected_packets += 1
            else:
                feedback_result = self.arq.on_feedback(packet, now_ns)
                if feedback_result.event.disposition in (
                    FeedbackDisposition.ACKNOWLEDGED, FeedbackDisposition.NEGATIVE
                ):
                    self._last_arq_feedback_ns = now_ns
                self._enqueue_result(
                    self.queue.enqueue_update(feedback_result.update, now_ns)
                )
        return tuple(delivered)

    def receiver_metrics(self, now_ns: int) -> dict | None:
        """Return fresh peer-reported ARQ ACK/NACK statistics for cognitive policy."""
        self._require_active()
        if (type(now_ns) is not int or now_ns < 0
                or self._last_arq_feedback_ns is None):
            return None
        age_ns = now_ns - self._last_arq_feedback_ns
        if age_ns < 0:
            return None
        feedback = self.arq.snapshot(now_ns).feedback
        total = feedback.received_acks + feedback.received_nacks
        if total <= 0:
            return None
        return {
            "packet_error_rate": feedback.received_nacks / total,
            "measured_ns": self._last_arq_feedback_ns,
            "sample_count": total,
        }

    def attach_voice_transmitter(self, voice_transmitter) -> None:
        from adaptive_sdr.multimedia.voice_transport import VoiceTransmitter

        if not isinstance(voice_transmitter, VoiceTransmitter):
            raise ValueError("expected a VoiceTransmitter")
        if voice_transmitter.flow is not self.flow or voice_transmitter.queue is not self.queue:
            raise ValueError("voice transmitter must share this MAC flow controller and queue")
        if self._voice_transmitter is not None:
            raise RuntimeError("a voice transmitter is already attached")
        self._voice_transmitter = voice_transmitter

    def detach_voice_transmitter(self, voice_transmitter) -> None:
        if self._voice_transmitter is voice_transmitter:
            self._voice_transmitter = None

    def eligible(self, lease_id: int, actual_start_ns: int) -> bool:
        self._require_active()
        if self._voice_transmitter is not None:
            return self._voice_transmitter.eligible(lease_id, actual_start_ns)
        return self.queue.eligible(lease_id, actual_start_ns)

    def prepare_next(self, phy_sequence: int, now_ns: int):
        """Lease and adapt the next packet; None means the queue is idle."""
        self._require_active()
        self.poll(now_ns)
        if self._voice_transmitter is not None:
            return self._voice_transmitter.prepare_next(phy_sequence, now_ns)
        return self.queue.prepare_next(phy_sequence, now_ns)

    def complete(self, lease_id: int, result: PhyTxResult) -> None:
        """Report local transport completion; peer ACK remains ARQ-owned."""
        self._require_active()
        if self._voice_transmitter is not None:
            self._voice_transmitter.complete(lease_id, result)
        else:
            self.queue.complete(lease_id, result)

    def _require_active(self):
        if self._closed or self.connection.session is None:
            raise RuntimeError("MAC session is closed")

    def snapshot(self, now_ns: int) -> MacRuntimeSnapshot:
        active = not self._closed and self.connection.session is not None
        queue = self.queue.snapshot(now_ns)
        arq = self.arq.snapshot(now_ns)
        return MacRuntimeSnapshot(
            active, self.connection.local_address, self.connection.peer_address,
            queue.queued_packets, len(arq.bitmap.window.arq.pending_packets),
            arq.bitmap.window.arq.acknowledged_messages, len(self._received),
            self._rejected_packets, arq, self.flow.snapshot(now_ns),
            self.quality.snapshot(now_ns), self.health.snapshot(now_ns),
            self.transmitter.snapshot(),
        )

    def close(self) -> None:
        self._closed = True
        self._delivered.clear()
        self._received.clear()


class UhdMacRuntime:
    """Drive one MacNodeRuntime through its matching hardware-time TDD endpoint.

    A caller owns the RadioSession, connection handshake and shared PPS
    timebase. This adapter owns the MAC packet pump and enforces the same
    queue lease/completion semantics for timed UHD transport.
    """

    def __init__(self, node: MacNodeRuntime, radio_endpoint) -> None:
        from adaptive_sdr.hardware.tdd_endpoint import UhdTddRadioEndpoint

        if not isinstance(node, MacNodeRuntime):
            raise ValueError("expected a MacNodeRuntime")
        if not isinstance(radio_endpoint, UhdTddRadioEndpoint):
            raise ValueError("expected a UhdTddRadioEndpoint")
        if radio_endpoint.port is not node.port:
            raise ValueError("UHD endpoint and MAC runtime must share the same TDD port")
        self.node, self.radio_endpoint = node, radio_endpoint
        self._phy_sequence = 0
        self._closed = False

    @classmethod
    def establish(
        cls,
        connection: ConnectionEndpoint,
        radio_endpoint,
        model: CompactModel,
        *,
        timeout_s: float = 20.0,
        receive_timeout: float = 0.25,
        identity=None,
        trust_store=None,
        require_secure: bool = False,
        expected_peer_device_id: str | None = None,
    ):
        """Perform the four-message MAC connection handshake over timed UHD.

        Call on both peers at approximately the same time after both radios
        share the configured TDD plan and synchronized hardware timebase.
        The initiator starts the handshake; the responder listens. No session
        is returned unless both the local handshake and peer transcript pass.
        """
        import time
        from math import isfinite

        from adaptive_sdr.hardware.tdd_endpoint import UhdTddRadioEndpoint
        from adaptive_sdr.intelligence.compact_acm import ROBUST

        if not isinstance(connection, ConnectionEndpoint):
            raise ValueError("expected a MAC ConnectionEndpoint")
        if type(require_secure) is not bool:
            raise ValueError("require_secure must be boolean")
        if require_secure and (identity is None or trust_store is None):
            raise ValueError("secure peer mode requires a local DeviceIdentity and pinned TrustStore")
        if require_secure and (
            not isinstance(expected_peer_device_id, str) or not expected_peer_device_id
        ):
            raise ValueError("secure peer mode requires an explicit expected_peer_device_id")
        if not isinstance(radio_endpoint, UhdTddRadioEndpoint):
            raise ValueError("expected a UhdTddRadioEndpoint")
        if radio_endpoint.port.local_address != connection.local_address:
            raise ValueError("radio endpoint address does not match connection")
        if radio_endpoint.port.peer_address != connection.peer_address:
            raise ValueError("radio endpoint peer does not match connection")
        if radio_endpoint.port.scheduler.role != connection.role:
            raise ValueError("radio endpoint role does not match connection")
        if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                or not isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("timeout_s must be positive and finite")
        if (isinstance(receive_timeout, bool) or not isinstance(receive_timeout, (int, float))
                or not isfinite(receive_timeout) or receive_timeout <= 0):
            raise ValueError("receive_timeout must be positive and finite")

        deadline = time.monotonic() + timeout_s
        sequence = 0
        outbound = None
        if connection.role.value == "initiator":
            outbound = connection.start(radio_endpoint.session.hardware_time_ns())
        while time.monotonic() < deadline:
            if connection.session is not None and outbound is None:
                port = radio_endpoint.port
                if require_secure:
                    from adaptive_sdr.security.tdd import SecureTddScheduledPort
                    from adaptive_sdr.security.uhd_handshake import UhdSecurePeerHandshake

                    channel = UhdSecurePeerHandshake.establish(
                        connection, radio_endpoint, identity, trust_store,
                        timeout_s=min(timeout_s, 15.0),
                        expected_peer_device_id=expected_peer_device_id,
                    )
                    port = SecureTddScheduledPort(
                        port.scheduler.plan, connection.role,
                        connection.local_address, connection.peer_address,
                        connection.limits, sample_rate_hz=port.sample_rate_hz,
                        secure_channel=channel,
                    )
                    radio_endpoint.port = port
                return cls(MacNodeRuntime(connection, port, model), radio_endpoint)
            if outbound is not None:
                radio_endpoint.send_packet(
                    outbound, phy_sequence=sequence,
                    modulation=ROBUST[0], coding=ROBUST[1],
                )
                sequence = (sequence + 1) & 0xFFFFFFFF
                outbound = None
            reception = radio_endpoint.receive_peer_slot(timeout=receive_timeout)
            observed_ns = radio_endpoint.session.hardware_time_ns()
            for accepted in reception.result.accepted:
                reply = connection.on_packet(accepted.packet, observed_ns)
                if reply is not None:
                    outbound = reply
                    break
            if outbound is None and connection.role.value == "initiator":
                outbound = connection.poll(observed_ns)
            if connection.state == ConnectionState.FAILED:
                raise ConnectionError(connection.failure_reason or "MAC handshake failed")
        raise TimeoutError("MAC peer handshake did not establish before timeout")

    def send_next(self):
        """Transmit at most one queued packet in this endpoint's owned TDD slot."""
        if self._closed:
            raise RuntimeError("UHD MAC runtime is closed")
        now_ns = self.radio_endpoint.session.hardware_time_ns()
        schedule_ns = now_ns + 2 * self.radio_endpoint.minimum_lead_ns
        lease = self.node.prepare_next(self._phy_sequence, schedule_ns)
        if lease is None:
            return None
        sequence = self._phy_sequence
        try:
            eligible = self.node.eligible(
                lease.lease_id, lease.adaptive.burst.reservation.start_ns
            )
            if not eligible:
                raise RuntimeError("TX lease expired before its reserved TDD slot")
            sent = self.radio_endpoint.send_prepared_packet(lease.adaptive)
            observed_ns = self.radio_endpoint.session.hardware_time_ns()
            self.node.complete(
                lease.lease_id, PhyTxResult(sequence, True, observed_ns)
            )
            self._phy_sequence = (sequence + 1) & 0xFFFFFFFF
            return sent
        except Exception as exc:
            observed_ns = self.radio_endpoint.session.hardware_time_ns()
            self.node.complete(
                lease.lease_id,
                PhyTxResult(sequence, False, observed_ns, str(exc) or type(exc).__name__),
            )
            raise

    def receive_next(self, *, timeout: float = 0.1):
        """Capture the peer's scheduled slot and deliver decoded MAC SDUs."""
        if self._closed:
            raise RuntimeError("UHD MAC runtime is closed")
        reception = self.radio_endpoint.receive_peer_slot(timeout=timeout)
        now_ns = self.radio_endpoint.session.hardware_time_ns()
        return self.node.receive(reception.result, reception.iq, now_ns)

    def service_once(self, *, receive_timeout: float = 0.1):
        """Advance timers, transmit one packet if queued, then service peer RX."""
        now_ns = self.radio_endpoint.session.hardware_time_ns()
        self.node.poll(now_ns)
        sent = self.send_next()
        received = self.receive_next(timeout=receive_timeout)
        return {"transmitted": sent is not None, "delivered": received}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.node.close()
