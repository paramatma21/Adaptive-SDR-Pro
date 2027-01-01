# Phase 16.15 — Application Logging and Error Handling

## Implementation

Added `ApplicationLoggingService`, a thread-safe application event/error log for desktop service orchestration and presentation.

- Immutable records include UTC timestamp, severity, message, subsystem, optional session ID, exception type, and normalized context.
- Bounded in-memory history prevents unbounded growth and reports total and evicted record counts.
- Snapshot exposes recent records and warning/error totals.
- Convenience methods support DEBUG, INFO, WARNING, ERROR, and exception reporting.
- An optional standard-library `logging.Logger` receives the same event with structured `extra` fields. The service does not configure global logging or create files implicitly.
- Close is idempotent and rejects new records.

The service does not swallow or retry subsystem exceptions and does not claim a subsystem recovered because an error was logged. Callers remain responsible for state transitions and recovery policy. No GUI changes are included in this milestone.

## Validation

Focused tests: **12 passed** (developer-reported).

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" -m pytest -v tests/test_desktop_logging.py
```
