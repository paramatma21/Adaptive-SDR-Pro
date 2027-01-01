from pathlib import Path

import pytest

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.runtime import MacNodeRuntime
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort


MODEL = CompactModel.load(
    Path(__file__).resolve().parents[1] / "configs" / "phase9_compact_acm_model.json"
)


def established_pair():
    initiator = ConnectionEndpoint(
        101, 202, ConnectionRole.INITIATOR, nonce_factory=lambda: 10101
    )
    responder = ConnectionEndpoint(
        202, 101, ConnectionRole.RESPONDER, nonce_factory=lambda: 20202
    )
    request = initiator.start(0)
    response = responder.on_packet(request, 1)
    confirm = initiator.on_packet(response, 2)
    ready = responder.on_packet(confirm, 3)
    initiator.on_packet(ready, 4)
    assert initiator.session is not None
    assert responder.session is not None
    assert initiator.session.session_id == responder.session.session_id
    return initiator, responder


def test_mac_node_runtime_binds_real_established_session_and_port():
    initiator, _ = established_pair()
    port = TddScheduledPort(
        TddPlan(), ConnectionRole.INITIATOR, 101, 202, initiator.limits
    )
    runtime = MacNodeRuntime(initiator, port, MODEL)

    snapshot = runtime.snapshot(4)

    assert snapshot.active
    assert snapshot.local_address == 101
    assert snapshot.peer_address == 202
    assert snapshot.queued_packets == 0
    assert snapshot.pending_reliable_packets == 0
    assert snapshot.received_messages == 0
    runtime.close()


def test_mac_node_runtime_rejects_unbound_or_unestablished_port():
    initiator, _ = established_pair()
    wrong_peer = TddScheduledPort(
        TddPlan(), ConnectionRole.INITIATOR, 101, 303, initiator.limits
    )
    with pytest.raises(ValueError, match="does not match"):
        MacNodeRuntime(initiator, wrong_peer, MODEL)

    pending = ConnectionEndpoint(303, 404, ConnectionRole.INITIATOR)
    pending_port = TddScheduledPort(
        TddPlan(), ConnectionRole.INITIATOR, 303, 404, pending.limits
    )
    with pytest.raises(ValueError, match="established"):
        MacNodeRuntime(pending, pending_port, MODEL)


def test_mac_node_runtime_rejects_operations_after_close():
    initiator, _ = established_pair()
    port = TddScheduledPort(
        TddPlan(), ConnectionRole.INITIATOR, 101, 202, initiator.limits
    )
    runtime = MacNodeRuntime(initiator, port, MODEL)
    runtime.close()

    with pytest.raises(RuntimeError, match="closed"):
        runtime.poll(5)
