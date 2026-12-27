"""CPU-only MAC hot-path microbenchmark; run with PYTHONPATH=src.

The exact workload also runs on Phase 9.17. Compare separate processes
on the same host; rates are software operations, not network goodput.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.adaptive_profile import AdaptiveProfileTransmitter
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole as Role
from adaptive_sdr.mac.sequencing import SequencedFragmentationEndpoint
from adaptive_sdr.mac.sliding_window import SlidingWindowConfig
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort
from adaptive_sdr.mac.transmission_queue import TransmissionQueue


def pair():
    a=ConnectionEndpoint(11,22,Role.INITIATOR,MacLimits(max_pdu_bytes=512),nonce_factory=lambda:101)
    b=ConnectionEndpoint(22,11,Role.RESPONDER,a.limits,nonce_factory=lambda:202)
    a.on_packet(b.on_packet(a.on_packet(b.on_packet(a.start(0),1),2),3),4)
    return a,b


def packet_trial(messages):
    a,b=pair()
    tx,rx=SequencedFragmentationEndpoint(a),SequencedFragmentationEndpoint(b)
    payload=bytes(i%251 for i in range(tx.fragment_payload_bytes*16))
    requests=tuple(ServiceRequest(i+1,1,payload,DeliveryPolicy.RELIABLE,i+4) for i in range(messages))
    start=perf_counter_ns()
    batches=tuple(tx.fragment(req,req.submitted_ns) for req in requests)
    tx_ns=perf_counter_ns()-start
    received=0
    start=perf_counter_ns()
    for batch in batches:
        for p in batch.packets:
            result=rx.on_packet(p,batch.message_id+4)
            if result.message is not None:
                if result.message.indication.payload!=payload:
                    raise RuntimeError('reassembly payload mismatch')
                received+=1
    rx_ns=perf_counter_ns()-start
    n=sum(len(b.packets) for b in batches)
    if received!=messages or n!=16*messages:
        raise RuntimeError('unexpected workload or delivery count')
    return n/ (tx_ns/1e9), n/(rx_ns/1e9)


def queue_trial(iterations,model):
    a,_=pair()
    arq=AdaptiveTimeoutEndpoint(a,window_config=SlidingWindowConfig(64))
    port=TddScheduledPort(TddPlan(),Role.INITIATOR,11,22,a.limits)
    queue=TransmissionQueue(AdaptiveProfileTransmitter(ChannelFeedbackEndpoint(a),port,model),arq)
    req=ServiceRequest(1,1,b'x'*(arq.fragment_payload_bytes*64),DeliveryPolicy.RELIABLE,4)
    if not queue.enqueue_update(arq.submit(req,4).update,4).accepted:
        raise RuntimeError('benchmark queue admission failed')
    start=perf_counter_ns()
    for _ in range(iterations):
        s=queue.snapshot(4)
        if s.queued_packets!=64 or s.queued_bytes!=64*512:
            raise RuntimeError('queue invariant violated')
    elapsed=perf_counter_ns()-start
    return iterations/(elapsed/1e9)


def run(messages=300,repeats=5,model_path=None):
    if not 1<=messages<=2000 or not 1<=repeats<=20:
        raise ValueError('messages must be 1..2000 and repeats 1..20')
    model=CompactModel.load(model_path or Path(__file__).resolve().parents[1]/'configs'/'phase9_compact_acm_model.json')
    packet_trial(min(messages,20))
    queue_trial(20,model)
    tx=[]; rx=[]; queue=[]
    for _ in range(repeats):
        a,b=packet_trial(messages); tx.append(a); rx.append(b)
        queue.append(queue_trial(messages*4,model))
    return {
        'workload': {'messages_per_trial':messages,'packets_per_message':16,
                     'queue_packets':64,'queue_snapshots_per_trial':messages*4,'repeats':repeats},
        'median_tx_fragment_packets_per_s':round(median(tx),1),
        'median_rx_reassembly_packets_per_s':round(median(rx),1),
        'median_queue_snapshots_per_s':round(median(queue),1),
        'payload_verification':'PASS',
        'scope':'CPU MAC processing only, no PHY, RF, or end-to-end throughput',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--messages',type=int,default=300)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--model',type=Path,default=None)
    args=p.parse_args()
    print(json.dumps(run(args.messages,args.repeats,args.model),indent=2))


if __name__=='__main__':
    main()
