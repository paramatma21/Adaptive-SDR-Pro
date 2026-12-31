"""Launch the Adaptive SDR Pro unified desktop application."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sdr.desktop.application import run


if __name__ == "__main__":
    run()
