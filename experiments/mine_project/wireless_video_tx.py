#!/usr/bin/env python3
"""Laptop 1: select video and transmit via existing verified B210 TX.

Install next to asdr_air_protocol.py inside 'mine project' ONCE.
No files need be copied to Laptop 2 when choosing a new video.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import asdr_air_protocol_video as air


def pick_video():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    path = filedialog.askopenfilename(title='Select short MP4/MOV/WEBM video to send wirelessly',
            filetypes=[('Video', '*.mp4 *.mov *.avi *.mkv *.webm *.m4v'), ('All files', '*.*')])
    root.destroy()
    if not path:
        raise SystemExit('Video selection cancelled. No RF transmitted.')
    return Path(path)


def find_existing_tx(root):
    options = [root/'b210_transmitter_package'/'b210_transmitter_package'/'adaptive_sdr_transmitter_live.py',
               root/'b210_transmitter_package'/'adaptive_sdr_transmitter_live.py']
    for p in options:
        if p.is_file(): return p
    raise FileNotFoundError('Cannot find your existing adaptive_sdr_transmitter_live.py')


def prepare(video: Path, root: Path):
    import numpy as np
    data = video.read_bytes()
    payload, info = air.create_metadata(video.name, data)
    directory = root/'transmitter'
    if not directory.is_dir():
        raise FileNotFoundError('Expected existing project folder: '+str(directory))
    identifier = info['sha256'][:16]
    sym_path = directory/f'air_{identifier}_symbols.c64'
    man_path = directory/f'air_{identifier}_manifest.json'
    # Generate a fresh stream atomically and DO NOT modify the working old-image/audio files.
    with tempfile.NamedTemporaryFile(mode='wb',dir=directory,suffix='.tmp',delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(air.pilot_symbols().tobytes())
            for _ in range(air.METADATA_REPEATS):
                stream.write(air.bpsk_symbols(air.packet_bytes(air.METADATA_ID,payload)).tobytes())
            for k in range(info['packets']):
                chunk=data[k*air.MAX_PAYLOAD:(k+1)*air.MAX_PAYLOAD]
                stream.write(air.bpsk_symbols(air.packet_bytes(k,chunk)).tobytes())
            # Extend the end of the last packet with constant symbols to
            # prevent transmit-filter truncation corrupting its final guard.
            stream.write(np.ones(air.FRAME_PAD_SYMBOLS,dtype=np.complex64).tobytes())
        finally:
            pass
    try:
        symbols=tmp.stat().st_size//8
        if symbols != air.frame_symbols(info):
            raise ValueError(f'Prepared symbols {symbols} != expected {air.frame_symbols(info)}')
        h=hashlib.sha256()
        with tmp.open('rb') as f:
            for chunk in iter(lambda: f.read(4*1024*1024),b''): h.update(chunk)
        os.replace(tmp,sym_path)
    finally:
        if tmp.exists(): tmp.unlink()
    # Existing GNU Radio transmitter has its own manifest validator.
    old_template = directory/'adaptive_transmission_info.json'
    if not old_template.is_file():
        raise FileNotFoundError('Original template manifest missing: '+str(old_template))
    m=json.loads(old_template.read_text(encoding='utf-8-sig'))
    m.update({'manifest_version':2,'created_utc':datetime.now(timezone.utc).isoformat(),
        'modulation':'BPSK','samples_per_symbol':air.SPS,'sample_rate_hz':air.RATE,
        'symbol_rate_hz':air.RATE//air.SPS,'stream_file':sym_path.name,
        'stream_symbols':symbols,'stream_bytes':symbols*8,'stream_sha256':h.hexdigest(),
        'expected_pulse_shaped_samples':symbols*air.SPS,
        'rrc':{'alpha':air.RRC_ALPHA,'span_symbols':11,'ntaps':air.RRC_TAPS},
        'pilot':{**m.get('pilot',{}),'id':'ASDR-PILOT-PRBS15-v1','symbols':air.PILOT_SYMBOLS},
        'channel_estimate':{'provenance':'UNMEASURED_RF','real_receiver_feedback':False},
        'source_file':{'name':info['name'],'bytes':info['size'],'sha256':info['sha256']},
        'in_band_metadata':True, 'sha256_and_packet_count_are_in_band':True,
        'sha256_note':'Video hash, size and packet count are sent in-band as CRC-protected metadata packets.',
        'air_protocol':air.MAGIC,'stream_file_abs':str(sym_path),
        'data':{'start_symbol':air.PILOT_SYMBOLS+air.METADATA_REPEATS*air.PACKET_SYMBOLS,
                'symbols':symbols-air.PILOT_SYMBOLS-air.METADATA_REPEATS*air.PACKET_SYMBOLS},
        'ai':{'selector':'TEST_OVERRIDE_NOT_AI','selected_modulation':'BPSK',
              'note':'Forced BPSK radio transfer, no live AI modulation selection'},
        'packets':info['packets'],
        'packet_format':{'id':'ASDR-FormatA-v1','packets':info['packets'],
            'metadata_packets':air.METADATA_REPEATS,'metadata_id':air.METADATA_ID,
            'full_packet_bytes':air.PACKET_BYTES,'full_packet_symbols':air.PACKET_SYMBOLS,
            'last_packet_bytes':air.OVERHEAD+air.last_payload_size(info),
            'last_packet_symbols':(air.OVERHEAD+air.last_payload_size(info))*8},
        'note':'Metadata (filename,size,SHA256,packet count) is transmitted over RF. No per-video side-channel.'})
    man_path.write_text(json.dumps(m,indent=2),encoding='utf-8')
    return sym_path,man_path,info


def main():
    p=argparse.ArgumentParser(description='Pick short video and transmit using B210 (BPSK, wireless metadata)')
    p.add_argument('--video',type=Path,help='Optional video path; otherwise open file picker')
    p.add_argument('--serial',default='36C3FB3',help='Verify with uhd_find_devices on Laptop 1')
    p.add_argument('--gain',type=float,default=50.0)
    p.add_argument('--freq',type=float,default=2.45e9)
    p.add_argument('--duration',type=float,default=180)
    p.add_argument('--prepare-only',action='store_true',help='Prepare without transmitting RF')
    p.add_argument('--self-test',action='store_true',help='Verify protocol and TX installation; no RF or files generated')
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    if a.self_test:
        try:
            tx=find_existing_tx(root)
            template=root/'transmitter'/'adaptive_transmission_info.json'
            if not template.is_file(): raise FileNotFoundError('TX manifest template missing: '+str(template))
            print('PASS: protocol',air.MAGIC,'pilot',len(air.pilot_symbols()),'symbols')
            print('PASS: transmitter',tx)
            print('PASS: existing manifest template',template)
            print('No files generated and no RF transmitted.')
            return 0
        except (OSError,ValueError,RuntimeError) as exc:
            print('SELF-TEST FAILED:',exc)
            return 1
    video=a.video or pick_video()
    video=Path(video).expanduser().resolve()
    if not video.is_file():p.error('Video file not found: '+str(video))
    try:
        stream,manifest,info=prepare(video,root)
        print(f'NEW VIDEO: {info["name"]} | {info["size"]:,} bytes | {info["packets"]} packets',flush=True)
        print(f'On-air metadata: name, size, packet count, SHA-256 {info["sha256"]}',flush=True)
        print(f'Frame: {air.frame_symbols(info)*air.SPS/air.RATE:.3f} s, repeated',flush=True)
        print('NO video, manifest or reference needs to be copied to Laptop 2.',flush=True)
        if a.prepare_only:
            print('PREPARE-ONLY PASS. RF was not transmitted.')
            return 0
        tx=find_existing_tx(root)
        cmd=[sys.executable,str(tx),'--manifest',str(manifest),'--transmit-rf',
             '--serial',a.serial,'--gain',str(a.gain),'--freq',str(a.freq),'--duration',str(a.duration)]
        print('Starting existing verified GNU Radio transmitter...',flush=True)
        # Leave TRANSMIT safety confirmation to the existing transmitter.
        return subprocess.call(cmd,cwd=str(root))
    except (OSError,ValueError) as exc:
        print('STOP:',exc)
        return 1

if __name__=='__main__':sys.exit(main())
