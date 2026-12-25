"""Shared multimedia sample-rate configuration; inherited by radio subprocesses."""
import os
SUPPORTED_RATES = (1000000, 2000000, 4000000, 8000000)
def sample_rate():
    rate = int(os.environ.get("ASDR_SAMPLE_RATE", "4000000"))
    if rate not in SUPPORTED_RATES:
        raise ValueError("ASDR_SAMPLE_RATE must be 1000000, 2000000, 4000000 or 8000000")
    return rate

def timing(rate=None):
    """(capture_s, feedback_s, listen_s) shared by BOTH laptops.

    Frames last frame_seconds * min(rate, 1e6) / rate, so at 4/8 MS/s the old 18/10/5 s windows were
    far longer than needed. The capture still covers at least two of the longest frames.
    Set ASDR_TIMING=legacy on BOTH laptops to restore the original windows.
    """
    rate = sample_rate() if rate is None else int(rate)
    if os.environ.get("ASDR_TIMING", "").lower() == "legacy" or rate < 2_000_000:
        return 18, 10, 5
    if rate < 4_000_000:
        return 12, 8, 4
    return 6, 6, 3


def listen_timeout(rate=None):
    """How long Laptop 1 waits for feedback before repeating a frame."""
    return 24.0 if timing(rate)[0] <= 6 else 60.0
