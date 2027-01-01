import hashlib

import pytest

from adaptive_sdr.desktop.services.transfer import FileDataTransferService
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.fragmentation import FragmentationEndpoint


def endpoints():
    a = ConnectionEndpoint(11, 22, ConnectionRole.INITIATOR,
                           MacLimits(65536, 256),
                           nonce_factory=iter((100, 101)).__next__)
    b = ConnectionEndpoint(22, 11, ConnectionRole.RESPONDER,
                           MacLimits(65536, 256),
                           nonce_factory=iter((200, 201)).__next__)
    req = a.start(0)
    response = b.on_packet(req, 1)
    confirm = a.on_packet(response, 2)
    ready = b.on_packet(confirm, 3)
    a.on_packet(ready, 4)
    return FragmentationEndpoint(a), FragmentationEndpoint(b)


def make_pair():
    left, right = endpoints()
    return FileDataTransferService(left), FileDataTransferService(right)


def deliver(batch, receiver, start=10):
    completed = None
    for i, packet in enumerate(reversed(batch.packets)):
        result = receiver.receive_packet(packet, start + i)
        if result is not None:
            completed = result
    return completed


def test_file_transfer_fragments_and_reassembles_with_sha256():
    tx, rx = make_pair()
    payload = bytes(range(256)) * 8
    batch = tx.send_file("sample.bin", payload, 7, 10)
    assert len(batch.packets) > 1
    assert batch.kind == "file"
    assert batch.name == "sample.bin"
    assert batch.sha256 == hashlib.sha256(payload).hexdigest()
    result = deliver(batch, rx)
    assert result.payload == payload
    assert result.name == "sample.bin"
    assert result.kind == "file"
    assert result.sha256 == batch.sha256


def test_generic_data_transfer_preserves_stream_and_policy():
    tx, rx = make_pair()
    batch = tx.send_data(b"hello data", 9, 10, DeliveryPolicy.BEST_EFFORT)
    result = deliver(batch, rx)
    assert result.payload == b"hello data"
    assert result.stream_id == 9
    assert result.kind == "data"


def test_single_packet_transfer_is_supported():
    tx, rx = make_pair()
    batch = tx.send_file("a.txt", b"small", 3, 10)
    result = deliver(batch, rx)
    assert result.payload == b"small"


@pytest.mark.parametrize("name", ["", ".", "..", "../evil.txt", "a/b", "a\\b", "bad\x00name"])
def test_file_names_must_be_safe_base_names(name):
    tx, _ = make_pair()
    with pytest.raises(ValueError):
        tx.send_file(name, b"content", 1, 10)


def test_empty_payload_and_invalid_policy_are_rejected():
    tx, _ = make_pair()
    with pytest.raises(ValueError):
        tx.send_data(b"", 1, 10)
    with pytest.raises(ValueError):
        tx.send_data(b"x", 1, 10, "reliable")


def test_snapshot_counts_outgoing_and_incoming_bytes():
    tx, rx = make_pair()
    payload = b"payload"
    batch = tx.send_file("a.bin", payload, 1, 10)
    assert tx.snapshot(10).outgoing_bytes == len(payload)
    result = deliver(batch, rx)
    assert result is not None
    snap = rx.snapshot(20)
    assert snap.incoming_transfers == 1
    assert snap.incoming_bytes == len(payload)


def test_close_blocks_future_transfers():
    tx, _ = make_pair()
    tx.close()
    with pytest.raises(RuntimeError, match="closed"):
        tx.send_data(b"x", 1, 10)
