import logging

import pytest

from adaptive_sdr.desktop.services.logging import (
    ApplicationLoggingService,
    LogLevel,
)


def test_records_structured_event_with_utc_timestamp_and_context():
    service = ApplicationLoggingService()
    record = service.info("radio opened", subsystem="radio", session_id="s1",
                          context={"serial": "36C3FB3", "rate": 1_000_000})
    assert record.level is LogLevel.INFO
    assert record.timestamp.tzinfo is not None
    assert record.subsystem == "radio"
    assert record.session_id == "s1"
    assert dict(record.context)["serial"] == "36C3FB3"


def test_warning_and_error_counters_are_aggregated():
    service = ApplicationLoggingService()
    service.warning("retrying")
    service.error("stream failed")
    service.log("CRITICAL", "shutdown failed")
    snapshot = service.snapshot()
    assert snapshot.warning_count == 1
    assert snapshot.error_count == 2
    assert snapshot.total_records == 3


def test_exception_record_keeps_type_without_retaining_exception_object():
    service = ApplicationLoggingService()
    error = OSError("device unavailable")
    record = service.exception("radio operation failed", error, subsystem="radio")
    assert record.error_type == "OSError"
    assert "device unavailable" not in repr(record)


def test_bounded_history_counts_evicted_records():
    service = ApplicationLoggingService(capacity=2)
    service.info("one")
    service.info("two")
    service.info("three")
    snapshot = service.snapshot()
    assert [record.message for record in snapshot.records] == ["two", "three"]
    assert snapshot.total_records == 3
    assert snapshot.dropped_records == 1


def test_snapshot_limit_returns_newest_records():
    service = ApplicationLoggingService()
    for item in range(4):
        service.info(str(item))
    assert [r.message for r in service.snapshot(limit=2).records] == ["2", "3"]
    assert service.snapshot(limit=0).records == ()


def test_optional_standard_logger_receives_structured_extra_fields():
    logger = logging.getLogger("asdr-test-logging")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    captured = []

    class Capture(logging.Handler):
        def emit(self, record):
            captured.append(record)

    handler = Capture()
    logger.addHandler(handler)
    try:
        service = ApplicationLoggingService(logger=logger)
        service.error("bad frame", subsystem="video", session_id="abc")
        assert captured[0].getMessage() == "bad frame"
        assert captured[0].asdr_subsystem == "video"
        assert captured[0].asdr_session_id == "abc"
    finally:
        logger.removeHandler(handler)


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError, match="capacity"):
        ApplicationLoggingService(capacity=capacity)


def test_rejects_invalid_event_fields_and_level():
    service = ApplicationLoggingService()
    with pytest.raises(ValueError, match="level"):
        service.log("TRACE", "message")
    with pytest.raises(ValueError, match="message"):
        service.info(" ")
    with pytest.raises(ValueError, match="subsystem"):
        service.info("message", subsystem="")
    with pytest.raises(ValueError, match="context"):
        service.info("message", context=[])


def test_close_is_idempotent_and_rejects_new_records():
    service = ApplicationLoggingService()
    service.close()
    service.close()
    assert service.snapshot().closed
    with pytest.raises(RuntimeError, match="closed"):
        service.info("after close")
