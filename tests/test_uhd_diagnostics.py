import sys
from types import SimpleNamespace
from adaptive_sdr.hardware.uhd_backend import UHDBackend


def test_async_events(monkeypatch):
    monkeypatch.setitem(sys.modules, "uhd", SimpleNamespace(types=SimpleNamespace(TXAsyncMetadata=SimpleNamespace)))
    events = iter(["underflow", "underflow", "burst_ack"])
    class Stream:
        def recv_async_msg(self, md, timeout):
            assert timeout == 0
            try:
                md.event_code = next(events)
                return True
            except StopIteration:
                return False
    b = UHDBackend()
    b.tx = Stream()
    assert b.poll_tx_events(limit=2) == {"underflow": 2}
    assert b.poll_tx_events() == {"burst_ack": 1}
    assert b.diagnostics()["tx_events"] == {"underflow": 2, "burst_ack": 1}
    assert b.poll_tx_events() == {}


def test_inactive_diagnostics():
    b = UHDBackend()
    assert b.poll_tx_events() == {}
    assert b.diagnostics()["rx_overflows"] == 0
    assert b.diagnostics()["tx_short_writes"] == 0
