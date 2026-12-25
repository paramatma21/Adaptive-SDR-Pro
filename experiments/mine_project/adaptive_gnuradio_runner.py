"""GNU Radio simulation worker. Run with radioconda Python, not normal Python."""
import argparse
import json
from pathlib import Path
import numpy as np
from gnuradio import gr, blocks, channels, digital

MODS = {'BPSK':1, 'QPSK':2, '8PSK':3, '16QAM':4, '64QAM':6}

def points_for(k):
    if k <= 3:
        return np.exp(2j*np.pi*np.arange(2**k)/(2**k)).tolist()
    side = int(np.sqrt(2**k))
    levels = np.arange(-(side-1),side,2)
    p = np.array([complex(x,y) for y in levels for x in levels])
    p /= np.sqrt(np.mean(np.abs(p)**2))
    return p.tolist()

def snr_test(noise, seed):
    rng=np.random.default_rng(seed)
    pilots=rng.choice([-1,1],10000).astype(np.complex64)
    tb=gr.top_block()
    src=blocks.vector_source_c(pilots.tolist(),False)
    chan=channels.channel_model(float(noise),0.,1.,[1+0j],int(seed),False)
    sink=blocks.vector_sink_c()
    tb.connect(src,chan,sink)
    tb.run()
    rx=np.asarray(sink.data(),dtype=np.complex64)
    matches=[]
    for lag in range(16):
        ref=pilots[lag:lag+len(rx)]
        if len(ref)==len(rx):
            matches.append((abs(np.vdot(ref,rx)),lag))
    if not matches:
        raise RuntimeError('Pilot alignment failed')
    lag=max(matches)[1]
    ref=pilots[lag:lag+len(rx)]
    gain=np.vdot(ref,rx)/np.vdot(ref,ref)
    signal=gain*ref
    signal_power=float(np.mean(np.abs(signal)**2))
    noise_power=float(np.mean(np.abs(rx-signal)**2))
    return 10*np.log10(signal_power/max(noise_power,1e-15)),max(noise_power,1e-15)

def transmit(frame_path, rx_path, mod, noise, seed):
    k=MODS[mod]
    payload=Path(frame_path).read_bytes()
    tx_bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8))
    if len(tx_bits)%k:
        tx_bits=np.pad(tx_bits,(0,k-len(tx_bits)%k))
    points=points_for(k)
    constellation=digital.constellation_calcdist(points,list(range(2**k)),2**k if k<=3 else 4,1,digital.constellation.NO_NORMALIZATION).base()
    tb=gr.top_block()
    src=blocks.vector_source_b(tx_bits.tolist(),False)
    pack=blocks.pack_k_bits_bb(k)
    mapper=digital.chunks_to_symbols_bc(points,1)
    channel=channels.channel_model(float(noise),0.,1.,[1+0j],int(seed),False)
    decoder=digital.constellation_decoder_cb(constellation)
    unpack=blocks.unpack_k_bits_bb(k)
    sink=blocks.vector_sink_b()
    tb.connect(src,pack,mapper,channel,decoder,unpack,sink)
    tb.run()
    rx_bits=np.asarray(sink.data(),dtype=np.uint8)
    Path(rx_path).write_bytes(np.packbits(rx_bits).tobytes())
    return len(tx_bits),len(rx_bits)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--noise',type=float,required=True)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--measure',action='store_true')
    ap.add_argument('--frame')
    ap.add_argument('--rx')
    ap.add_argument('--mod',choices=list(MODS))
    args=ap.parse_args()
    if not 0 <= args.noise <= 0.5:
        ap.error('noise must be between 0 and 0.5')
    if args.measure:
        snr,power=snr_test(args.noise,args.seed)
        print(json.dumps({'snr_db':float(snr),'noise_power':float(power)}))
    else:
        if not all([args.frame,args.rx,args.mod]):
            ap.error('--frame, --rx and --mod are required for transmission')
        tx,rx=transmit(args.frame,args.rx,args.mod,args.noise,args.seed)
        print(json.dumps({'tx_bits':tx,'rx_bits':rx,'offset_bits':3*MODS[args.mod]}))

if __name__=='__main__':
    main()
