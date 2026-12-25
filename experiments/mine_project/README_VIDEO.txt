LAPTOP 1: B210 wireless video transmitter (one-time setup)
========================================================
Extract ZIP ON LAPTOP 1 into existing directory:
C:\Users\rahul\OneDrive\Desktop\mine project

First, from PowerShell, verify:
cd 'C:\Users\rahul\OneDrive\Desktop\mine project'
& 'C:\Users\rahul\radioconda\python.exe' .\wireless_video_tx.py --self-test

Transmit a NEW short MP4/MOV/WEBM/MKV/AVI/M4V file (<1,500,000 bytes):
& 'C:\Users\rahul\radioconda\python.exe' .\wireless_video_tx.py --serial 36C3FB3 --gain 50 --duration 180

The GUI opens to choose a video. Type TRANSMIT only when prompted by the
existing working B210 transmitter. Frequency 2.45 GHz, rate 1 MS/s, BPSK,
4 samples/symbol. Use authorized and safe RF conditions. Verify current serial.

All video metadata and bytes are transmitted over RF. No per-video file transfer
or copy to laptop 2 is required. Local TX manifest/waveform auto-generated.
Image and audio scripts are preserved. THIS IS NOT LIVE VIDEO STREAMING OR AI.
