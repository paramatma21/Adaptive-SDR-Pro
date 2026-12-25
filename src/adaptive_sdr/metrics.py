"""Basic payload metrics; excludes protocol overhead from delivered bytes."""
import math


def goodput_bps(delivered_bytes: int, elapsed_seconds: float) -> float:
    if delivered_bytes < 0 or not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError('invalid measurement')
    return 8 * delivered_bytes / elapsed_seconds


def error_rate(errors: int, total: int) -> float:
    if total <= 0 or not 0 <= errors <= total:
        raise ValueError('invalid error counts')
    return errors / total
