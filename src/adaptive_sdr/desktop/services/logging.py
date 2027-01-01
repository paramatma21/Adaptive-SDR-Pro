"""Bounded structured application logging and error reporting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import logging
from threading import RLock
from typing import Mapping


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class ApplicationLogRecord:
    timestamp: datetime
    level: LogLevel
    message: str
    subsystem: str
    session_id: str | None
    error_type: str | None
    context: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ApplicationLoggingSnapshot:
    records: tuple[ApplicationLogRecord, ...]
    total_records: int
    dropped_records: int
    error_count: int
    warning_count: int
    closed: bool


class ApplicationLoggingService:
    """Thread-safe, bounded event log; does not configure global logging.

    Records are retained in memory for presentation and tests. Applications
    may supply a standard-library Logger to forward the same events to an
    existing configured logging destination. No file is created implicitly.
    """

    def __init__(self, capacity: int = 1000, logger: logging.Logger | None = None):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if logger is not None and not isinstance(logger, logging.Logger):
            raise ValueError("logger must be a logging.Logger or None")
        self._records: deque[ApplicationLogRecord] = deque(maxlen=capacity)
        self._capacity = capacity
        self._logger = logger
        self._total = 0
        self._errors = 0
        self._warnings = 0
        self._closed = False
        self._lock = RLock()

    def log(
        self,
        level: LogLevel | str,
        message: str,
        *,
        subsystem: str = "application",
        session_id: str | None = None,
        error: BaseException | None = None,
        context: Mapping[str, object] | None = None,
    ) -> ApplicationLogRecord:
        try:
            normalized = level if isinstance(level, LogLevel) else LogLevel(str(level).upper())
        except ValueError as exc:
            raise ValueError("level must be DEBUG, INFO, WARNING, ERROR, or CRITICAL") from exc
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if not isinstance(subsystem, str) or not subsystem.strip():
            raise ValueError("subsystem must be a non-empty string")
        if session_id is not None and (not isinstance(session_id, str) or not session_id):
            raise ValueError("session_id must be a non-empty string or None")
        if error is not None and not isinstance(error, BaseException):
            raise ValueError("error must be an exception or None")
        if context is not None and not isinstance(context, Mapping):
            raise ValueError("context must be a mapping or None")
        safe_context = tuple(sorted((str(k), str(v)) for k, v in (context or {}).items()))
        record = ApplicationLogRecord(
            timestamp=datetime.now(timezone.utc),
            level=normalized,
            message=message.strip(),
            subsystem=subsystem.strip(),
            session_id=session_id,
            error_type=None if error is None else type(error).__name__,
            context=safe_context,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("application logging service is closed")
            self._records.append(record)
            self._total += 1
            if normalized in (LogLevel.ERROR, LogLevel.CRITICAL):
                self._errors += 1
            if normalized is LogLevel.WARNING:
                self._warnings += 1
            logger = self._logger
        if logger is not None:
            py_level = getattr(logging, normalized.value)
            logger.log(
                py_level,
                "%s",
                record.message,
                extra={
                    "asdr_subsystem": record.subsystem,
                    "asdr_session_id": record.session_id,
                    "asdr_error_type": record.error_type,
                    "asdr_context": dict(record.context),
                },
                exc_info=(type(error), error, error.__traceback__) if error else None,
            )
        return record

    def debug(self, message: str, **kwargs) -> ApplicationLogRecord:
        return self.log(LogLevel.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs) -> ApplicationLogRecord:
        return self.log(LogLevel.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs) -> ApplicationLogRecord:
        return self.log(LogLevel.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs) -> ApplicationLogRecord:
        return self.log(LogLevel.ERROR, message, **kwargs)

    def exception(self, message: str, error: BaseException, **kwargs) -> ApplicationLogRecord:
        return self.log(LogLevel.ERROR, message, error=error, **kwargs)

    def snapshot(self, *, limit: int | None = None) -> ApplicationLoggingSnapshot:
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")
        with self._lock:
            records = tuple(self._records)
            if limit is not None:
                records = records[-limit:] if limit else ()
            return ApplicationLoggingSnapshot(
                records=records,
                total_records=self._total,
                dropped_records=max(0, self._total - len(self._records)),
                error_count=self._errors,
                warning_count=self._warnings,
                closed=self._closed,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed
