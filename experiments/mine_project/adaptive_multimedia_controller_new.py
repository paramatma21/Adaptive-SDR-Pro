"""AI-selected multimedia AWGN simulation. Run with Python containing pandas/sklearn."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, simpledialog
from datetime import datetime
import joblib
import pandas as pd
import numpy as np
import ai_reliability_guard as guard

ROOT=Path(__file__).resolve().parent
WORKER=ROOT/'adaptive_gnuradio_runner.py'
RADIO=Path.home()/'radioconda'/'python.exe'
PREAMBLE=bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
MODS={'BPSK':1,'QPSK':2,'8PSK':3,'16QAM':4,'64QAM':6}

def run_worker(*args):
    p=subprocess.run([str(RADIO),str(WORKER),*map(str,args)],cwd=str(ROOT),capture_output=True,text=True)
    if p.returncode:
        raise RuntimeError(f'GNU Radio failed:\n{p.stdout}\n{p.stderr}')
    lines=[s for s in p.stdout.splitlines() if s.strip().startswith('{')]
    if not lines:
        raise RuntimeError(f'GNU Radio did not return results:\n{p.stdout}\n{p.stderr}')
    return json.loads(lines[-1])

def main():
    root=tk.Tk();root.withdraw()
    try:
        path=filedialog.askopenfilename(title='Select image, audio or video')
        if not path:
            print('Cancelled');return
        source=Path(path)
        noise=simpledialog.askfloat('GNU Radio channel','Enter simulated noise voltage (0.001 to 0.5):',initialvalue=0.10,minvalue=0.001,maxvalue=0.5,parent=root)
        if noise is None:
            print('Cancelled');return
    finally:
        root.destroy()
    if not RADIO.is_file() or not WORKER.is_file():
        raise FileNotFoundError('radioconda Python or GNU Radio worker missing')
    print('Selected:',source)
    print('Simulated channel noise:',noise)
    measurement=run_worker('--noise',noise,'--measure')
    snr=float(measurement['snr_db']); power=float(measurement['noise_power'])
    print(f'Measured pilot SNR: {snr:.3f} dB | noise power: {power:.7f}')
    bundle=joblib.load(guard.MODEL_PATH)  # Only load your own trusted model.
    data=pd.read_csv(guard.DATA_PATH)
    if len(data)!=50000 or not guard.REQUIRED <= set(data.columns):
        raise ValueError('Training dataset is missing or incomplete')
    thresholds=guard.build_thresholds(data,float(bundle['ber_threshold']),0.5)
    decision=guard.predict(bundle,snr,power,thresholds,0.65)
    print('AI prediction:',decision['ai_prediction'])
    print('Guarded selection:',decision['selected'])
    print('Reason:',decision['reason'])
    if decision['selected']==guard.NONE:
        print('Transmission not attempted: no reliable modulation selected')
        return
    mod=decision['selected'];k=MODS[mod]
    payload=source.read_bytes()
    run_dir=ROOT/'adaptive_runs'/('ai_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run_dir.mkdir(parents=True,exist_ok=False)
    # Prefix guard bits preserve the preamble after the known three-symbol delay.
    frame=b'\xA5'*32+PREAMBLE+len(payload).to_bytes(8,'big')+payload+b'\xA5'*256
    tx=run_dir/'tx_frame.bin';rx=run_dir/'rx_bits_packed.bin'
    tx.write_bytes(frame)
    stats=run_worker('--noise',noise,'--frame',tx,'--rx',rx,'--mod',mod)
    bits=np.unpackbits(np.frombuffer(rx.read_bytes(),dtype=np.uint8))[:stats['rx_bits']]
    # GNU Radio channel output begins after three symbols; bit positions are known.
    shift=stats['offset_bits']
    marker=np.unpackbits(np.frombuffer(PREAMBLE,dtype=np.uint8))
    expected_marker_start=32*8-shift
    if expected_marker_start<0 or expected_marker_start+len(marker)>len(bits):
        raise RuntimeError('Preamble outside received bit range')
    observed=bits[expected_marker_start:expected_marker_start+len(marker)]
    marker_errors=int(np.count_nonzero(observed!=marker))
    print('Preamble errors:',marker_errors,'/',len(marker))
    start=expected_marker_start+len(marker)
    length_bits=bits[start:start+64]
    if len(length_bits)!=64:
        raise RuntimeError('Missing file-length header')
    declared=int.from_bytes(np.packbits(length_bits).tobytes(),'big')
    if declared!=len(payload):
        print('WARNING: Received length header differs from selected file')
    payload_start=start+64
    recovered_bits=bits[payload_start:payload_start+8*len(payload)]
    if len(recovered_bits)!=8*len(payload):
        raise RuntimeError('Insufficient received payload bits')
    recovered=np.packbits(recovered_bits).tobytes()
    suffix=source.suffix or '.bin'
    out=run_dir/('recovered_'+source.stem+suffix)
    out.write_bytes(recovered)
    a=hashlib.sha256(payload).hexdigest();b=hashlib.sha256(recovered).hexdigest()
    errors=int(np.count_nonzero(np.unpackbits(np.frombuffer(payload,dtype=np.uint8))!=recovered_bits))
    print('Modulation:',mod)
    print('Payload BER:',errors/(8*len(payload)) if payload else 0)
    print('Original SHA-256:',a)
    print('Recovered SHA-256:',b)
    print('Recovered file:',out)
    print('SUCCESS: EXACT FILE RECOVERY' if a==b and marker_errors==0 and declared==len(payload) else 'NOT EXACT: channel errors detected')
    print('Simulation only: no SDR hardware used.')

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('ERROR:',exc)
        sys.exit(1)
