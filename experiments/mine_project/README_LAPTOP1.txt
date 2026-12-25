ASDR B210 WIRELESS IMAGE TRANSFER - LAPTOP 1 (TRANSMITTER)
=========================================================
Install these two Python files ONCE in:
  C:\Users\rahul\OneDrive\Desktop\mine project
  asdr_air_protocol.py
  wireless_image_tx.py

Do not change the existing GNU Radio transmitter or its earlier working image.

Run PowerShell (with antennas installed and RF test authorized):
  cd 'C:\Users\rahul\OneDrive\Desktop\mine project'
  & 'C:\Users\rahul\radioconda\python.exe' .\wireless_image_tx.py --serial 36C3FB3 --gain 50 --duration 180

An image chooser opens. Select JPG/JPEG/PNG/BMP/WEBP (ideally <=250 KB for demo).
The script prepares the BPSK stream, embeds metadata in transmitted packets,
then invokes the EXISTING adaptive_sdr_transmitter_live.py.
Type exactly TRANSMIT when it asks for RF authorization.

Do NOT copy or send the image/manifest/reference to Laptop 2.
Only the RF link transfers the image and its metadata.

For preparation-only testing (NO RF):
  & 'C:\Users\rahul\radioconda\python.exe' .\wireless_image_tx.py --prepare-only

To choose an image path without the GUI:
  & 'C:\Users\rahul\radioconda\python.exe' .\wireless_image_tx.py --image 'C:\path\new.jpg' --serial 36C3FB3 --gain 50 --duration 180

IMPORTANT
- Check the serial with uhd_find_devices after swapping USRPs.
- Laptop 1 serial in your last working configuration: 36C3FB3.
- 2.45 GHz, sample rate 1 MS/s, 4 SPS, RRC 0.35, RF A TX/RX.
- This is BPSK only (AI auto-selection not implemented in this upgrade).
- The Windows GNU Radio/UHD hardware path still needs real testing for THIS version.
- The original successful software and old image/packet cache remain unchanged.
