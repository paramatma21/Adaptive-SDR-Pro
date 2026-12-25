ADAPTIVE SDR MULTIMEDIA PROJECT — COMPLETE ONE-FOLDER RX PACKAGE
=====================================================================

Role: Laptop 2, RECEIVER
Local USRP: Ettus USRP B210, serial 36C3FE5
Remote USRP: Ettus USRP B210, expected serial 36C3FB3

THIS ZIP HAS THE COMPLETE IDENTIFIED PROJECT SOURCE AND SUPPORT FILES.
It does NOT include Windows, Python, GNU Radio, UHD drivers, or actual USRP hardware.
Python 3.12 / radioconda with GNU Radio 3.10, UHD 4.8, NumPy, SciPy and Tkinter
must already be installed on each Windows 11 PC. The B210 WinUSB driver must
be installed and the B210 connected via USB 3.0. Do not assume any on-air test
passed solely because the source-code and offline tests pass.

STEP 1 — EXTRACT: Extract the ZIP. Keep every file and folder together.
         Do NOT run Python scripts from inside the ZIP archive.
STEP 2 — CHECK: Double-click CHECK_THIS_PC.bat. It verifies source hashes,
         GNU Radio/UHD imports, and optionally detects a USB USRP.
STEP 3 — START: Double-click START_SDR.bat. It opens RX_GUI.py.
STEP 4 — SET: Enter local serial 36C3FE5. Use the SAME 2.450 GHz main data
         and 2.460 GHz feedback frequencies on both GUIs (or matching permitted
         frequencies within the tuning range of both connected antennas).
STEP 5 — TEST: Start the RECEIVER (Laptop 2) first. Start TRANSMITTER (Laptop 1)
         afterward using a small JPEG and BPSK. Then test QPSK and 16-QAM;
         then MP3/audio and MP4/video with all three modulations.
STEP 6 — VERIFY: On Laptop 2 confirm exact received file, CRC-checked packets,
         SHA-256 verified. On Laptop 1 confirm a new matching feedback report.
         Remote serial is RF-REPORTED, NOT authenticated. Expected serial alone
         does NOT prove a live wireless connection.

Exactly three *user-selectable* data modulations: BPSK, QPSK, 16-QAM, plus
AI Automatic (Laptop 1). Older 64-QAM signal-processing definitions may remain
internally for on-air framing/sounding compatibility, but TX cannot select
64-QAM as a demonstration modulation.

Latest project-specific modem fixes:
  RX: _CROSS16 to combine repeated noisy 16-QAM captures of the same frame.
  RX _CROSS16 is limited to same-frame repetitions for a whole-file frame;
  it does not guarantee recovery of larger files with changing TX sequences.

OPTIONAL: See START_HERE.txt and HARDWARE_TEST_PLAN.txt for detailed instructions.
To check GUI logic offline, run: python RX_GUI.py --self-test
No live hardware results can be certified from this ZIP alone.


AI AUTOMATIC — REAL FEEDBACK FIRST (2026-12-23 UPDATE)
--------------------------------------------------
Both laptop folders MUST be upgraded as a matching pair. The protocol now
recognizes a measurement-only "probe" frame (zero multimedia data slots).

When AI Automatic is selected on Laptop 1:
  1. Start the receiver on Laptop 2 first. Use matching data/feedback GHz.
  2. Laptop 1 sends known channel-sounding signals (BPSK, QPSK, 16-QAM).
     No selected image/audio/video bytes are transmitted in this stage.
  3. Laptop 2 measures the real RF signal and transmits feedback.
  4. AI evaluates the fresh receiver feedback; it may request a second
     sounding report to confirm 16-QAM before the FIRST media-data frame.
  5. Only after a valid, reliable AI choice does actual file transmission
     start in the selected modulation. All file packets retain CRC/SHA.
  6. Without usable feedback, no media data is sent; a clear STOP is shown.

The sounding frame still uses standard BPSK metadata to let the receiver
identify it, but carries NO file-data packets; it tests all three schemes.
Fixed BPSK/QPSK/16-QAM operation is unchanged. The RX will NOT save
the sounding frame as a recovered file. Offline tests are not hardware proof.

ATTENTION: These probe frames require the updated receiver protocol and
link code in the matching Laptop 2 folder. Do not mix old and new versions.
