# Unified desktop media runtime dependencies

The default core install keeps audio/video dependencies optional. To enable
the desktop PTT/Opus audio path and prerecorded H.264 video path on the
development laptop, run from the repository root in PowerShell:

```powershell
& "$env:USERPROFILE\radioconda\envs\asdr-sdr\python.exe" -m pip install -e ".[dev,media]"
& "$env:USERPROFILE\radioconda\Scripts\conda.exe" install -n asdr-sdr -c conda-forge libopus -y
```

The `media` extra installs PyAV, sounddevice and Pillow. The native `libopus`
library is installed separately through conda-forge because the Opus codec
adapter loads the native library at runtime.

The audio devices are opened only after the user enables PTT voice and starts
Audio in the Communication page. Hold the PTT button to request the talk
floor; PCM frames are Opus encoded and submitted through the MAC voice QoS
queue. The video workflow accepts a user-selected local video file and
transmits H.264 access units through the MAC video stream.

If PyAV or native libopus is unavailable, the corresponding media service
fails during explicit enable/setup rather than silently substituting a
different codec. The core test suite therefore reports skips for those
optional native integrations when the libraries are absent.
