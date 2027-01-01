"""Phase 17.6: allocation-light simulation completion checks."""

from types import SimpleNamespace

import pytest

from adaptive_sdr.mac.architecture import DeliveryPolicy
from adaptive_sdr.mac.integrated_simulation import (
    SimulationMessage,
    _all_delivered_exact,
)


def _scenario(*, payload=b"payload", stream_id=2, policy=DeliveryPolicy.RELIABLE):
    message = SimulationMessage(11, 7, stream_id, b"payload", policy)
    indication = SimpleNamespace(payload=payload, stream_id=stream_id)
    nodes = {
        11: SimpleNamespace(
            connection=SimpleNamespace(peer_address=22),
            sent={7: 101},
        ),
        22: SimpleNamespace(received={101: (indication, policy)}),
    }
    return message, nodes


def test_completion_check_accepts_exact_peer_delivery_without_report_rows():
    message, nodes = _scenario()
    assert _all_delivered_exact((message,), nodes) is True


@pytest.mark.parametrize(
    "nodes_change",
    [
        lambda nodes: nodes[11].sent.clear(),
        lambda nodes: nodes[22].received.clear(),
        lambda nodes: nodes[22].received.__setitem__(
            101, (SimpleNamespace(payload=b"corrupt", stream_id=2), DeliveryPolicy.RELIABLE)
        ),
        lambda nodes: nodes[22].received.__setitem__(
            101, (SimpleNamespace(payload=b"payload", stream_id=3), DeliveryPolicy.RELIABLE)
        ),
        lambda nodes: nodes[22].received.__setitem__(
            101, (SimpleNamespace(payload=b"payload", stream_id=2), DeliveryPolicy.BEST_EFFORT)
        ),
    ],
)
def test_completion_check_rejects_missing_or_mismatched_delivery(nodes_change):
    message, nodes = _scenario()
    nodes_change(nodes)
    assert _all_delivered_exact((message,), nodes) is False
