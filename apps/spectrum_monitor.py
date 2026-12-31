"""Launch the Adaptive SDR Pro real-time spectrum monitor from a checkout."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sdr.gui.spectrum_monitor import run


if __name__ == "__main__":
    run()
