from pathlib import Path
from types import SimpleNamespace

from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.desktop.services.mac_transfer import MacFileDataTransferService
from adaptive_sdr.desktop.services.transfer import FileDataTransferService, _KIND_FILE
from adaptive_sdr.mac.runtime import UhdMacRuntime


class _Node:
    def __init__(self):
        self.requests = []

    def submit(self, request, now_ns):
        self.requests.append(request)
        return SimpleNamespace(accepted=True)


class _Session:
    def hardware_time_ns(self):
        return 500


class _Runtime(UhdMacRuntime):
    def __init__(self):
        self.node = _Node()
        self.radio_endpoint = SimpleNamespace(session=_Session())
        self.closed = False

    def service_once(self):
        return {"transmitted": False, "delivered": ()}

    def close(self):
        self.closed = True


def test_file_transfer_submits_reliable_sdu_through_live_mac_and_verifies_rx():
    runtime = _Runtime()
    mac = MacCommunicationService(runtime)
    transfer = MacFileDataTransferService(mac)
    mac.start()

    submission = transfer.send_file("sample.bin", b"file-content")

    assert submission.accepted
    assert submission.kind == "file"
    assert submission.name == "sample.bin"
    assert runtime.node.requests[0].policy.value == "reliable"
    assert runtime.node.requests[0].stream_id == transfer.stream_id

    envelope = FileDataTransferService._encode(
        _KIND_FILE, b"received.bin", b"remote-content"
    )
    transfer._on_delivery(SimpleNamespace(
        stream_id=transfer.stream_id, payload=envelope, received_ns=900
    ))
    received, = transfer.receive_completed()
    assert received.name == "received.bin"
    assert received.payload == b"remote-content"
    assert received.sha256
    assert transfer.snapshot().incoming_transfers == 1

    transfer.close()
    mac.close()
    assert runtime.closed
