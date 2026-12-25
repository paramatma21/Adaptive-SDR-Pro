"""Packetized stop-and-wait ARQ over the existing GNU Radio AWGN simulation.
Requires adaptive_gnuradio_runner.py, adaptive_multimedia_controller_new.py,
ai_reliability_guard.py, trained model, dataset, radioconda on user's machine.
CRC-32 detects corruption; retransmissions are simulated with independent noise seeds.
This is NOT a hardware feedback link or a forward-error-correction implementation.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import zlib

import joblib
import numpy as np
import pandas as pd

import ai_reliability_guard as guard
from adaptive_multimedia_controller_new import ROOT, RADIO, WORKER, PREAMBLE, run_worker

NOISES = [0.05, 0.10, 0.20, 0.30, 0.40]
PREFIX = b'\xA5' * 32
TAIL = b'\xA5' * 32
FIELDS = ['noise_voltage','snr_db','ai_prediction','modulation','status','packets',
          'attempts','retransmissions','crc_failures','split_events','delivered_packets','sha256_match','run_folder','error']

def pick_file():
    root=tk.Tk(); root.withdraw()
    try:
        path=filedialog.askopenfilename(parent=root,title='Select image, audio, or video for CRC + ARQ test')
        return Path(path) if path else None
    finally:
        root.destroy()

def packet_frame(index:int, piece:bytes)->bytes:
    header=(index.to_bytes(4,'big')+len(piece).to_bytes(2,'big')+
            (zlib.crc32(piece)&0xffffffff).to_bytes(4,'big'))
    return PREFIX+PREAMBLE+header+piece+TAIL

def try_packet(index, piece, mod, noise, seed, tx, rx):
    tx.write_bytes(packet_frame(index,piece))
    stats=run_worker('--noise',noise,'--seed',seed,'--frame',tx,'--rx',rx,'--mod',mod)
    bits=np.unpackbits(np.frombuffer(rx.read_bytes(),dtype=np.uint8))[:int(stats['rx_bits'])]
    start=8*len(PREFIX)-int(stats['offset_bits'])
    needed=8*(len(PREAMBLE)+10+len(piece))
    if start<0 or start+needed>len(bits):
        return False,None,'short frame'
    data=np.packbits(bits[start:start+needed]).tobytes()
    if data[:len(PREAMBLE)]!=PREAMBLE:
        return False,None,'preamble'
    header=data[len(PREAMBLE):len(PREAMBLE)+10]
    received_index=int.from_bytes(header[:4],'big')
    received_length=int.from_bytes(header[4:6],'big')
    received_crc=int.from_bytes(header[6:10],'big')
    received=data[len(PREAMBLE)+10:]
    if received_index!=index or received_length!=len(piece):
        return False,None,'header'
    if (zlib.crc32(received)&0xffffffff)!=received_crc:
        return False,None,'crc'
    return True,received,'ok'

def run_condition(source,payload,mod,noise,folder,packet_size,max_retries,min_packet_size):
    folder.mkdir(parents=True,exist_ok=False)
    tx=folder/'tx_packet.bin'; rx=folder/'rx_packet_bits.bin'
    original_packets=(len(payload)+packet_size-1)//packet_size
    rebuilt=bytearray()
    attempts=0
    failures=0
    successful_packets=0
    split_events=0
    next_id=0

    def deliver(piece):
        nonlocal attempts, failures, successful_packets, split_events, next_id
        # Assign a fresh sequence ID to every physical packet, including split children.
        packet_id=next_id
        next_id+=1
        for retry in range(max_retries+1):
            attempts+=1
            # Unique reproducible noise realization per physical packet/attempt.
            seed=42+packet_id*1009+retry*7919
            good,received,reason=try_packet(packet_id,piece,mod,noise,seed,tx,rx)
            if good:
                successful_packets+=1
                return received
            failures+=1
        if len(piece)<=min_packet_size:
            return None
        midpoint=len(piece)//2
        if midpoint<min_packet_size:
            return None
        split_events+=1
        print(f'    Packet {packet_id}: {len(piece)} bytes failed; splitting into '
              f'{midpoint} + {len(piece)-midpoint} bytes',flush=True)
        left=deliver(piece[:midpoint])
        if left is None:
            return None
        right=deliver(piece[midpoint:])
        if right is None:
            return None
        return left+right

    for i in range(original_packets):
        piece=payload[i*packet_size:(i+1)*packet_size]
        recovered_piece=deliver(piece)
        if recovered_piece is None:
            return {'status':'FAILED_RETRY_LIMIT','packets':original_packets,
                    'attempts':attempts,'retransmissions':attempts-successful_packets,
                    'crc_failures':failures,'sha256_match':False,
                    'split_events':split_events,'delivered_packets':successful_packets}
        rebuilt.extend(recovered_piece)
        if (i+1)%100==0 or i+1==original_packets:
            print(f'    Original chunks delivered: {i+1}/{original_packets}; '
                  f'attempts: {attempts}; splits: {split_events}',flush=True)
    recovered=bytes(rebuilt)
    match=hashlib.sha256(recovered).digest()==hashlib.sha256(payload).digest()
    (folder/('recovered_'+source.name)).write_bytes(recovered)
    return {'status':'PASS' if match else 'FAIL_SHA256','packets':original_packets,
            'attempts':attempts,'retransmissions':attempts-successful_packets,
            'crc_failures':failures,'sha256_match':match,
            'split_events':split_events,'delivered_packets':successful_packets}

def main():
    parser=argparse.ArgumentParser(description='AI + GNU Radio CRC-32 ARQ simulation')
    parser.add_argument('--packet-size',type=int,default=1024)
    parser.add_argument('--max-retries',type=int,default=5)
    parser.add_argument('--min-packet-size',type=int,default=256)
    parser.add_argument('--noise',type=float,nargs='*',default=NOISES,
                        help='Simulated noise levels, defaults to 0.05 0.10 0.20 0.30 0.40')
    args=parser.parse_args()
    if not 1<=args.min_packet_size<=args.packet_size<=60000 or not 0<=args.max_retries<=100:
        parser.error('require 1 <= min-packet-size <= packet-size <= 60000 and max-retries 0..100')
    if not args.noise or any(not 0<=n<=0.5 for n in args.noise):
        parser.error('noise levels must be in 0..0.5')
    if not RADIO.is_file() or not WORKER.is_file():
        raise FileNotFoundError('radioconda or adaptive_gnuradio_runner.py missing')
    source=pick_file()
    if source is None:
        print('Cancelled; no changes made');return
    payload=source.read_bytes()
    if not payload: raise ValueError('Choose a nonempty file')
    print(f'Selected: {source}\nBytes: {len(payload):,}; packet size: {args.packet_size}; '
          f'max retries per packet: {args.max_retries}; minimum packet size: {args.min_packet_size}')
    bundle=joblib.load(guard.MODEL_PATH) # Load only your trusted local model.
    data=pd.read_csv(guard.DATA_PATH)
    if len(data)!=50000 or not guard.REQUIRED<=set(data.columns):
        raise ValueError('Expected complete 50,000-row training dataset')
    thresholds=guard.build_thresholds(data,float(bundle['ber_threshold']),0.5)
    parent=ROOT/'adaptive_runs'/('packet_arq_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    parent.mkdir(parents=True,exist_ok=False)
    rows=[]
    for noise in args.noise:
        row=dict.fromkeys(FIELDS,'');row['noise_voltage']=noise
        print(f'\nNoise voltage: {noise:.3f}',flush=True)
        try:
            measurement=run_worker('--noise',noise,'--measure')
            snr=float(measurement['snr_db']);power=float(measurement['noise_power'])
            decision=guard.predict(bundle,snr,power,thresholds,0.65)
            mod=decision['selected']
            row.update(snr_db=round(snr,4),ai_prediction=decision['ai_prediction'],modulation=mod)
            print(f'  SNR {snr:.2f} dB | AI {decision["ai_prediction"]} | Guard {mod}')
            if mod==guard.NONE:
                row['status']='SKIPPED_NO_RELIABLE_MODULATION'
            else:
                folder=parent/f'noise_{noise:.3f}_{mod}'
                row['run_folder']=str(folder)
                row.update(run_condition(source,payload,mod,noise,folder,args.packet_size,args.max_retries,args.min_packet_size))
            print(f'  {row["status"]} | attempts {row["attempts"]} | retransmissions {row["retransmissions"]}')
        except Exception as exc:
            row['status']='ERROR';row['error']=str(exc)
            print('  ERROR:',exc)
        rows.append(row)
        with (parent/'packet_arq_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    print('\n===== ADAPTIVE PACKET RECOVERY SUMMARY =====')
    for row in rows:
        print(f'Noise {row["noise_voltage"]:.3f} | SNR {row["snr_db"]} | '
              f'{row["modulation"]} | {row["status"]} | retransmissions {row["retransmissions"]}')
    print('CSV:',parent/'packet_arq_results.csv')
    print('Simulation only: packet splits and retries are software-controlled; no over-the-air ACK channel.')

if __name__=='__main__':
    main()
