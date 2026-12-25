B210 AUDIO TRANSMITTER — LAPTOP 1
================================
This is an extension of the user's working B210 BPSK image link.
Preserves original image code. Requires preexisting transmitter/ directory
and b210_transmitter_package/.../adaptive_sdr_transmitter_live.py.

Install the ZIP contents in:
C:\Users\rahul\OneDrive\Desktop\mine project

On Laptop 1 PowerShell:
cd 'C:\Users\rahul\OneDrive\Desktop\mine project'
& 'C:\Users\rahul\radioconda\python.exe' .\wireless_audio_tx.py --serial 36C3FB3 --gain 50 --duration 180

Select a short WAV or MP3 when prompted. Existing transmitter asks you to
type TRANSMIT before RF begins. Use only an authorized, safe RF configuration.
No AUDIO or per-audio metadata/manifest is copied to Laptop 2.

For preparation only (no RF):
& 'C:\Users\rahul\radioconda\python.exe' .\wireless_audio_tx.py --prepare-only

Accepted audio: WAV, MP3, M4A, AAC, FLAC, OGG, OPUS; max size 1,500,000 bytes.
Start with <100 KB, as long files need more repeats to recover every packet.
The RF protocol is forced BPSK, not live AI-selected modulation.
One-time installation of MATCHING receiver program on Laptop 2 is necessary.
