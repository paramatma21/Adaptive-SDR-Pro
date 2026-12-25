#!/usr/bin/env python3
"""Offline, CRC-verified BPSK Format-A image recovery for the ASDR B210 project.

The RF frame is: 10,000-symbol BPSK PRBS pilot followed by Format-A packets:
32 A5 guard bytes + 16-byte preamble + packet id(4 BE), length(2 BE),
CRC32(4 BE), payload <=1024 bytes + 32 A5 guard bytes.

This script NEVER transmits or connects to SDR hardware. It finds the PRBS pilot
from the exact pulse-shaped TX waveform reference; estimates CFO; matched-filters
and demodulates *received* symbols; CRC-verifies packets independently across all
available repeated frames; and writes a JPEG ONLY if every packet is received
and the image SHA-256 matches the transmitter manifest.

Requires Python 3.10+, NumPy, SciPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage, optimize, signal

HEADER_SKIP = 128                 # known pulse-shaped pilot start transient
PILOT_SEARCH_SAMPLES = 4096      # 1,024 pilot symbols (4 sps)
BLOCK_SAMPLES = 250_000
PREAMBLE = bytes.fromhex('D391C57A2E6B84F04DA732E956B1C80F')
GUARD = bytes([0xA5]) * 32
SPS = 4
RRC_NTAPS = 45
RRC_ALPHA = 0.35
from asdr_rate import sample_rate
RATE = sample_rate()
SEARCH_RADIUS = 48              # tolerates TX/RX clock drift in the initial cycles
MIN_PILOT_SCORE = 0.15


def rrc_taps():
    """Receive RRC matched-filter taps (scale irrelevant for bit decisions)."""
    x = (np.arange(RRC_NTAPS, dtype=np.float64) - (RRC_NTAPS - 1) / 2) / SPS
    b = RRC_ALPHA
    taps = np.empty_like(x)
    for i, t in enumerate(x):
        if abs(t) < 1e-12:
            taps[i] = 1 + b * (4 / np.pi - 1)
        elif abs(abs(t) - 1 / (4 * b)) < 1e-10:
            taps[i] = b / np.sqrt(2) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * b))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * b))
            )
        else:
            taps[i] = (np.sin(np.pi * t * (1-b))
                       + 4 * b * t * np.cos(np.pi * t * (1+b))) / (
                            np.pi * t * (1 - (4*b*t)**2))
    return (taps / np.sqrt(np.sum(taps*taps))).astype(np.float32)


def correlation_candidates(rx, tx, limit=12):
    """CFO-tolerant differential cross-correlation over the existing recording."""
    if len(tx) < HEADER_SKIP + PILOT_SEARCH_SAMPLES or len(rx) < PILOT_SEARCH_SAMPLES:
        raise ValueError('Reference or capture too short for a pilot search.')
    ref = np.asarray(tx[HEADER_SKIP:HEADER_SKIP+PILOT_SEARCH_SAMPLES], dtype=np.complex64)
    lag = 4
    dref = ref[lag:] * np.conj(ref[:-lag])
    refpow = float(np.vdot(dref, dref).real)
    kernel = np.conj(dref[::-1])
    found = []
    for lo in range(0, len(rx) - len(ref) + 1, BLOCK_SAMPLES):
        hi = min(len(rx), lo + BLOCK_SAMPLES + len(ref) - 1)
        seg = np.asarray(rx[lo:hi], dtype=np.complex64)
        diff = seg[lag:] * np.conj(seg[:-lag])
        if len(diff) < len(dref):
            continue
        corr = signal.fftconvolve(diff, kernel, mode='valid')
        ps = np.abs(diff).astype(np.float64)**2
        prefix = np.empty(len(ps)+1, dtype=np.float64)
        prefix[0] = 0
        np.cumsum(ps, out=prefix[1:])
        energy = prefix[len(dref):] - prefix[:-len(dref)]
        score = (np.abs(corr)**2) / np.maximum(energy*refpow, 1e-20)
        valid = min(BLOCK_SAMPLES, len(rx)-len(ref)+1-lo)
        score = score[:valid]
        if not len(score):
            continue
        j = int(np.argmax(score))
        found.append((float(score[j]), lo+j))
    found.sort(reverse=True)
    kept = []
    for score, pos in found:
        if all(abs(pos-p) > 2000 for _,p in kept):
            kept.append((score, pos))
        if len(kept) >= limit:
            break
    return kept


def estimate_cfo(rx, tx, pos, rate=RATE):
    """Use the pilot's actual waveform for accurate CFO estimation, not lag-4 alone.

    Lag-4 CFO estimates can have a substantial bias in real noisy captures;
    FFT + coherent refinement over ~32k known pilot samples avoids that bias.
    """
    n = min(32000, len(tx) - HEADER_SKIP, len(rx) - pos)
    if n < PILOT_SEARCH_SAMPLES:
        raise ValueError('Incomplete pilot near capture boundary.')
    ref = np.asarray(tx[HEADER_SKIP:HEADER_SKIP+n], dtype=np.complex128)
    obs = np.asarray(rx[pos:pos+n], dtype=np.complex128)
    product = obs * np.conj(ref)
    nfft = sfft.next_fast_len(n*8)
    sp = sfft.fft(product, nfft)
    freqs = sfft.fftfreq(nfft, 1/rate)
    inds = np.flatnonzero(np.abs(freqs) < 20000)
    peak = int(inds[np.argmax(np.abs(sp[inds]))])
    coarse = float(freqs[peak])
    step = rate/nfft
    times = np.arange(n, dtype=np.float64) / rate
    def goodness(f):
        return abs(np.sum(product * np.exp(-2j*np.pi*f*times)))**2
    opt = optimize.minimize_scalar(lambda f: -goodness(f),
                                   bounds=(coarse-2*step, coarse+2*step),
                                   method='bounded', options={'xatol':1e-3})
    cfo = float(opt.x)
    coh = float(goodness(cfo) / max(
        np.vdot(ref,ref).real * np.vdot(obs,obs).real, 1e-20))
    return cfo, coh


def optimize_start(rx, tx, found, rate):
    """Select a trustworthy real pilot and its fine sample alignment."""
    trial = []
    for diff_score, pos in found[:8]:
        if diff_score < MIN_PILOT_SCORE:
            break
        for d in range(-2,3):
            at=pos+d
            if at<0:continue
            try:
                f,coh=estimate_cfo(rx,tx,at,rate)
            except ValueError:
                continue
            trial.append((coh*diff_score,coh,diff_score,at,f))
        if trial and max(t[1] for t in trial)>0.6:
            break
    if not trial:
        raise RuntimeError('No reliable pilot found. No image was written.')
    _,coh,diff_score,pos,cfo=max(trial)
    if coh < 0.30:
        raise RuntimeError(f'Pilot is too weak for reliable decoding: coherence={coh:.3f}')
    return pos-HEADER_SKIP, cfo, coh, diff_score


def decode_frame_packet(matched, pkt_start, nbits, cfo, rate, pattern, radius):
    """Find and demodulate packet from RX IQ only. No TX payload bits are used."""
    # matched filter delay: 22 TX samples + 22 RX samples = 44 samples
    predicted=int(round(pkt_start + 44))
    first=predicted-radius
    nhead=len(pattern)
    last=predicted+radius+(nhead-1)*SPS
    if first < 0 or last >= len(matched):
        return None
    # CFO mix once over the short local window. Time origin is arbitrary.
    local=np.asarray(matched[first:last+1],dtype=np.complex64)
    phase=np.exp(-2j*np.pi*cfo*np.arange(len(local),dtype=np.float64)/rate)
    local=local*phase
    offsets=np.arange(nhead)*SPS
    pnorm=float(np.linalg.norm(pattern))
    best_score=-1.0
    best_position=None
    for delta in range(radius*2+1):
        z=local[delta+offsets]
        score=abs(np.vdot(pattern,z))/(pnorm*max(np.linalg.norm(z),1e-15))
        if score>best_score:
            best_score=float(score)
            best_position=first+delta
    if best_position is None or best_score<0.6:
        return None
    ix=best_position+np.arange(nbits)*SPS
    if ix[-1]>=len(matched):
        return None
    z=np.asarray(matched[ix],dtype=np.complex128)
    z*=np.exp(-2j*np.pi*cfo*(ix-best_position)/rate)
    ph=float(np.angle(np.vdot(pattern,z[:nhead])))
    soft=np.real(z*np.exp(-1j*ph))
    return z,soft,best_score,best_position-predicted


def variants(z,soft,header_pattern):
    """Independent BPSK decisions: fixed phase, then decision-directed phase tracking."""
    yield 'fixed', np.packbits((soft<0).astype(np.uint8)).tobytes()
    norm=z/(np.abs(z)+1e-15)
    sq=norm*norm
    for width in (101,301):
        sm=ndimage.uniform_filter1d(sq,size=width,mode='nearest')
        half_phase=np.unwrap(np.angle(sm))*0.5
        tracked=np.real(z*np.exp(-1j*half_phase))
        if np.dot(header_pattern,tracked[:len(header_pattern)])<0:
            tracked=-tracked
        yield f'phase-track-{width}', np.packbits((tracked<0).astype(np.uint8)).tobytes()


def packet_payload(frame, expected_id, expected_length):
    if len(frame) != 32+16+10+expected_length+32:
        return None
    if frame[:32]!=GUARD or frame[32:48]!=PREAMBLE or frame[-32:]!=GUARD:
        return None
    ident=int.from_bytes(frame[48:52], 'big')
    size=int.from_bytes(frame[52:54], 'big')
    crc=int.from_bytes(frame[54:58], 'big')
    if ident!=expected_id or size!=expected_length:
        return None
    payload=frame[58:58+size]
    if crc != zlib.crc32(payload):
        return None
    return payload


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--rx',type=Path,required=True,help='Recorded Laptop-2 complex64 IQ')
    p.add_argument('--reference',type=Path,required=True,help='Exact TX dry-run pulse-shaped .c64')
    p.add_argument('--manifest',type=Path,required=True,help='TX adaptive_transmission_info.json')
    p.add_argument('--output',type=Path,default=Path('recovered_wireless_image.jpg'))
    p.add_argument('--report',type=Path,default=Path('image_recovery_report.json'))
    p.add_argument('--cache',type=Path,default=Path('verified_packets_cache.json'),
                   help='Persist CRC-verified RX packets across separate captures')
    p.add_argument('--search-radius',type=int,default=SEARCH_RADIUS)
    args=p.parse_args(argv)
    for path in [args.rx,args.reference,args.manifest]:
        if not path.is_file():
            p.error(f'Missing input: {path}')
    if not 4 <= args.search_radius <= 256:
        p.error('--search-radius must be 4..256 samples')
    if args.rx.stat().st_size%8 or args.reference.stat().st_size%8:
        p.error('IQ files must contain a whole number of complex64 samples')
    manifest=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    if (manifest.get('modulation')!='BPSK' or manifest.get('sample_rate_hz')!=RATE or
        manifest.get('samples_per_symbol')!=SPS or
        manifest.get('packet_format',{}).get('id')!='ASDR-FormatA-v1'):
        p.error('The manifest does not describe the supported BPSK Format-A waveform')
    npackets=int(manifest['packets'])
    full_packet_symbols=int(manifest['packet_format']['full_packet_symbols'])
    last_bytes=int(manifest['packet_format']['last_packet_bytes'])
    total_bytes=int(manifest['source_file']['bytes'])
    expected_hash=str(manifest['source_file']['sha256']).lower()
    tx=np.memmap(args.reference,dtype=np.complex64,mode='r')
    rx=np.memmap(args.rx,dtype=np.complex64,mode='r')
    if len(tx)!=int(manifest['expected_pulse_shaped_samples']):
        p.error(f'TX reference length {len(tx)} does not match manifest')
    if len(rx)<PILOT_SEARCH_SAMPLES:
        p.error('RX capture is too short')
    print(f'TX waveform: {len(tx):,} samples ({len(tx)/RATE:.3f} s)')
    print(f'RX capture : {len(rx):,} samples ({len(rx)/RATE:.3f} s)')
    print(f'Packets    : {npackets}, expected original size {total_bytes:,} bytes')
    print('Searching known pilot with CFO-insensitive correlation ...',flush=True)
    found=correlation_candidates(rx,tx)
    if not found:
        print('No pilot candidates detected')
        return 2
    print('Best pilot differential score: %.4f' % found[0][0],flush=True)
    try:
        anchor,cfo,coh,diff_score=optimize_start(rx,tx,found,RATE)
    except RuntimeError as exc:
        print('STOP:',exc)
        return 2
    print(f'Pilot reference at RX sample {anchor+HEADER_SKIP:,}; frame start ~{anchor:,}')
    print(f'Corrected CFO {cfo:+.2f} Hz; coherent pilot correlation {coh:.3f}')
    print('Applying offline matched filter ...',flush=True)
    matched=signal.lfilter(rrc_taps(),[1],rx).astype(np.complex64)
    header=np.frombuffer(GUARD+PREAMBLE,dtype=np.uint8)
    pattern=(1-2*np.unpackbits(header).astype(np.float32)).astype(np.float32)
    packet_symbol_start=int(manifest['pilot']['symbols'])
    frame_samples=len(tx)
    # Include partial repetition that started before the capture began.
    left=int(math.floor((-anchor-frame_samples)/frame_samples))
    right=int(math.ceil((len(rx)-anchor)/frame_samples))+1
    obtained={}
    count=Counter()
    # Cache contains ONLY payloads already decoded from real RX and checked with
    # an in-band CRC. It allows recovery to continue across separate captures.
    if args.cache.is_file():
        try:
            previous=json.loads(args.cache.read_text(encoding='utf-8'))
            if (previous.get('version')!=1 or
                previous.get('expected_sha256')!=expected_hash or
                previous.get('expected_packets')!=npackets):
                raise ValueError('Cache belongs to a different image/manifest')
            for key, entry in previous.get('packets',{}).items():
                k=int(key)
                payload=bytes.fromhex(entry['hex'])
                expected_len=(last_bytes-90 if k==npackets-1 else
                              int(manifest['packet_format']['full_packet_bytes'])-90)
                if not (0<=k<npackets and len(payload)==expected_len and
                        hashlib.sha256(payload).hexdigest()==entry['sha256']):
                    raise ValueError(f'Cache packet {k} failed integrity check')
                obtained[k]=payload
            count['loaded_cached_packets']=len(obtained)
            print(f'Loaded {len(obtained)} verified packets from previous captures.')
        except (ValueError,KeyError,TypeError) as exc:
            p.error(f'Packet cache cannot be used: {exc}')
    valid_by_cycle={}
    for cycle in range(left,right+1):
        frame_base=anchor+cycle*frame_samples
        valid=0
        visited=0
        for k in range(npackets):
            nbytes=last_bytes if k==npackets-1 else int(manifest['packet_format']['full_packet_bytes'])
            sym_index=packet_symbol_start+k*full_packet_symbols
            first_sample=frame_base+sym_index*SPS+44
            last_sample=first_sample+nbytes*8*SPS
            if first_sample<args.search_radius or last_sample+args.search_radius>=len(rx):
                continue
            # A prior, CRC-verified RX payload need not be re-decoded.
            if k in obtained:
                continue
            visited+=1
            count['complete_packet_slots']+=1
            res=decode_frame_packet(matched,frame_base+sym_index*SPS,
                                    nbytes*8,cfo,RATE,pattern,args.search_radius)
            if res is None:
                count['no_header']+=1
                continue
            z,soft,header_score,offset=res
            count['headers']+=1
            success=False
            for method,data in variants(z,soft,pattern):
                payload=packet_payload(data,k,nbytes-90)
                if payload is not None:
                    count['crc_verified_packets']+=1
                    if k not in obtained:
                        obtained[k]=payload
                        count['new_packets']+=1
                    valid+=1
                    success=True
                    break
            if not success:
                count['crc_failures']+=1
        if visited:
            valid_by_cycle[str(cycle)]={'complete_slots':visited,'valid_packets':valid}
            print(f'Repetition {cycle:+d}: {valid}/{visited} packet slots passed CRC; '
                  f'total unique {len(obtained)}/{npackets}',flush=True)
    # Save packet evidence even if an image is not complete. The next capture
    # can fill missing IDs without redoing any successfully verified packets.
    args.cache.parent.mkdir(parents=True,exist_ok=True)
    args.cache.write_text(json.dumps({
        'version':1,'expected_sha256':expected_hash,'expected_packets':npackets,
        'packets':{str(k):{'hex':value.hex(),
                           'sha256':hashlib.sha256(value).hexdigest()}
                   for k,value in sorted(obtained.items())}},indent=2),encoding='utf-8')
    missing=[i for i in range(npackets) if i not in obtained]
    report={
        'status':'incomplete' if missing else 'all_packets_crc_valid',
        'rx_file':args.rx.name,'reference_file':args.reference.name,
        'capture_samples':len(rx),'pilot_frame_start_sample':anchor,
        'pilot_differential_correlation':round(diff_score,6),
        'pilot_coherent_correlation':round(coh,6),'estimated_cfo_hz':round(cfo,3),
        'expected_packets':npackets,'crc_verified_unique_packets':len(obtained),
        'missing_packet_ids':missing,'per_repetition':valid_by_cycle,
        'statistics':dict(count),
        'original_image_bytes':total_bytes,'expected_sha256':expected_hash,
        'output_written':False,'cache_file':str(args.cache),
    }
    if not missing:
        image=b''.join(obtained[k] for k in range(npackets))
        actual=hashlib.sha256(image).hexdigest()
        report['recovered_sha256']=actual
        if len(image)==total_bytes and actual==expected_hash:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_bytes(image)
            report['output_written']=True
            report['status']='exact_sha256_verified'
            print(f'\nSUCCESS: EXACT IMAGE RECOVERED -> {args.output.resolve()}')
            print(f'SHA-256: {actual}')
        else:
            report['status']='sha256_mismatch'
            print('\nSTOP: All packet CRCs passed but image SHA-256/length failed. No JPEG written.')
    else:
        print(f'\nINCOMPLETE: {len(obtained)}/{npackets} packets CRC verified; '
              f'{len(missing)} missing. No JPEG was written.')
        print('Missing packet IDs:',missing)
        print('Use a longer repeat capture with the same TX settings; no TX code change is necessary.')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Cache : {args.cache.resolve()}')
    print(f'Report: {args.report.resolve()}')
    return 0 if report['status']=='exact_sha256_verified' else 2


if __name__=='__main__':
    sys.exit(main())
