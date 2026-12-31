# Applications

## Real-time spectrum monitor

Launch the live USRP B210 spectrum monitor from the repository root:

```powershell
python apps/spectrum_monitor.py
```

The application uses the UHD Python API and Tkinter from the selected Python
environment. Select a detected device serial, enter the RX center frequency,
sample rate, gain, and a calibrated idle-noise power reference, then start
monitoring. It displays the measured IQ power spectrum and live occupancy /
interference indicators from the actual RX stream.

The current monitor observes the configured receive channel around one center
frequency. It does not perform a multi-frequency sweep, automatically tune
channels, or transmit. A calibrated noise reference is required; do not treat
the default or an arbitrary value as a valid calibration. RF operation remains
subject to local spectrum authorization and device limits.
