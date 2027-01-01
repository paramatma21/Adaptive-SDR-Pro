"""Phase 9.20 — cumulative software/evidence audit, never opens SDR hardware."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET
import zlib

from adaptive_sdr.intelligence.compact_acm import CompactModel, ROBUST, profile_samples
from adaptive_sdr.intelligence.phase8_validation import Evidence, check_junit, require
from adaptive_sdr.mac.connection import ConnectionRole, ConnectionSession
from adaptive_sdr.mac.fragmentation import DataFragment
from adaptive_sdr.mac.integrated_simulation import MTU, NODES, SimulationConfig, default_messages
from adaptive_sdr.mac.sequencing import SEQUENCED_OVERHEAD_BYTES, SequencedFragment
from adaptive_sdr.mac.tdd import TddConfig, TddPlan, sample_airtime_ns

ENVIRONMENTS=('asdr-sdr','asdr-ai')
MILESTONES=(
    ('unified MAC architecture','test_mac_architecture'),
    ('packet identification and addressing','test_mac_packet_addressing'),
    ('connection establishment','test_mac_connection'),
    ('connection health monitoring','test_mac_health'),
    ('packet fragmentation and reassembly','test_mac_fragmentation'),
    ('packet sequencing','test_mac_sequencing'),
    ('ACK/NACK','test_mac_feedback'),
    ('selective repeat ARQ','test_mac_arq'),
    ('sliding window protocol','test_mac_sliding_window'),
    ('bitmap ACK','test_mac_bitmap_ack'),
    ('adaptive retransmission timeouts','test_mac_adaptive_timeout'),
    ('bidirectional TDD','test_mac_tdd'),
    ('fast channel quality feedback','test_mac_channel_feedback'),
    ('AI controlled modulation and FEC','test_mac_adaptive_profile'),
    ('transmission queue management','test_mac_transmission_queue'),
    ('QoS and traffic prioritization','test_mac_qos'),
    ('congestion and flow control','test_mac_flow_control'),
    ('high-speed packet processing','test_mac_packet_processing'),
    ('integrated bidirectional MAC simulation','test_mac_integrated_simulation'),
)
FINAL_TEST_MODULE='test_phase9_validation'
MODEL_PATH='configs/phase9_compact_acm_model.json'
TRAINER_PATH='src/adaptive_sdr/intelligence/compact_acm.py'
HASH=re.compile(r'[0-9a-f]{64}\Z')
COMMIT=re.compile(r'[0-9a-f]{40}\Z')


def _int(v,minimum=0,maximum=None):
    return type(v) is int and v>=minimum and (maximum is None or v<=maximum)


def _positive(v):
    return type(v) in (int,float) and math.isfinite(v) and v>0


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _git(root,*args):
    return subprocess.run(['git','-C',str(root),*args],check=True,
                          capture_output=True,text=True).stdout.strip()


def get_source(root):
    branch=_git(root,'branch','--show-current')
    commit=_git(root,'rev-parse','HEAD')
    require(branch=='develop' and COMMIT.fullmatch(commit),'expected a develop commit')
    require(_git(root,'rev-parse','refs/remotes/origin/develop')==commit,
            'local develop does not match origin/develop after pull')
    require(not _git(root,'status','--porcelain','--untracked-files=normal'),
            'Git working tree must be clean; preserve or resolve local changes')
    return {'branch':branch,'commit':commit,'clean':True}


def write_new(path,value):
    """Never overwrite earlier evidence."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def record_runtime(environment,root):
    import numpy as np
    import platform
    require(environment in ENVIRONMENTS and Path(sys.prefix).name.lower()==environment,
            'run runtime capture from the named Conda environment')
    source=get_source(root)
    result={'environment':environment,'source':source,'python':platform.python_version(),
            'numpy':np.__version__,'system':platform.system()}
    if environment=='asdr-sdr':
        from gnuradio import gr
        import uhd
        result.update(gnuradio=str(gr.version()),uhd_import=True,
                      uhd_version=str(getattr(uhd,'__version__','not exposed')))
    else:
        import torch
        require(torch.cuda.is_available() and torch.version.cuda,'CUDA unavailable')
        x=torch.ones((256,256),dtype=torch.float32,device='cuda')
        y=x@x
        torch.cuda.synchronize()
        require(bool(torch.all(y==256).item()),'CUDA computation mismatch')
        result.update(torch=str(torch.__version__),cuda=str(torch.version.cuda),
                      gpu=torch.cuda.get_device_name(0),cuda_available=True,computation_pass=True)
    return result


def expected_tests(root,module):
    """Read required named unittest methods without importing test code."""
    path=Path(root)/'tests'/(module+'.py')
    require(path.is_file(),f'missing test module {module}')
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    expected=set()
    for item in tree.body:
        if isinstance(item,ast.ClassDef):
            expected.update((item.name,m.name) for m in item.body
                            if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)) and m.name.startswith('test_'))
        elif isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef)) and item.name.startswith('test_'):
            expected.add(('',item.name))
    require(bool(expected),f'no named tests in {module}')
    return expected


def check_mac_junit(path,root,e,environment):
    # Reuse Phase 8's tested pytest 9 subtest aggregate reconciliation;
    # it requires foundation/Phase 8 and native AI cases in asdr-ai.
    outcome=check_junit(path,e,require_native=environment=='asdr-ai')
    cases=list(ET.parse(path).getroot().iter('testcase'))
    passed={c.get('classname','')+'::'+c.get('name','') for c in cases if c.find('skipped') is None}
    for module in ('test_contracts','test_reed_solomon','test_fast_sync'):
        require(any(module in name.split('::')[0].split('.') for name in passed),
                f'earlier cumulative suite missing executed {module}')
    coverage={}
    for module in [m for _,m in MILESTONES]+[FINAL_TEST_MODULE]:
        expected=expected_tests(root,module)
        actual=set()
        for case in cases:
            cls=case.get('classname','').split('.')
            if module not in cls: continue
            require(case.find('skipped') is None,f'required MAC test skipped: {module}::{case.get("name")}')
            index=cls.index(module)
            actual.add(('.'.join(cls[index+1:]),case.get('name','').split('[',1)[0]))
        require(expected<=actual,f'{module} missing named executed cases: {sorted(expected-actual)}')
        coverage[module]=len(expected)
    outcome['mac_named_cases']=sum(coverage.values())
    outcome['mac_modules']=coverage
    return outcome


def check_model(root,e):
    path=e.check(Path(root)/MODEL_PATH)
    raw=e.json(path)
    model=CompactModel.load(path)
    meta=raw['training']
    # Git checkout on Windows may convert LF to CRLF; the original trainer
    # digest was computed over LF source, not the platform's line endings.
    trainer=e.check(Path(root)/TRAINER_PATH)
    require(meta['trainer_sha256']==_sha(trainer.read_bytes().replace(b'\r\n',b'\n')),
            'compact model trainer provenance mismatch')
    require(meta['source']=='simulation' and meta['fit_split']=='train' and meta['seed']==914
            and _int(meta['train_groups'],1) and _int(meta['test_groups'],1)
            and meta['train_groups']>meta['test_groups']
            and meta['candidate_trials']==(meta['train_groups']+meta['test_groups'])*len(model.buckets)*len(model.profiles)
            and meta['heldout_decisions']==meta['test_groups']*len(model.buckets)
            and _int(meta['heldout_crc_successes'],0,meta['heldout_decisions'])
            and _int(meta['heldout_fallbacks'],0,meta['heldout_decisions'])
            and sum(meta['heldout_profiles'].values())==meta['heldout_decisions']
            and HASH.fullmatch(meta['trace_sha256']), 'invalid compact ACM training evidence')
    return model,{'sha256':e.files[str(path)],'training':meta}


def check_benchmark(report):
    require(report['workload']=={'messages_per_trial':300,'packets_per_message':16,
                                 'queue_packets':64,'queue_snapshots_per_trial':1200,'repeats':5}
            and report['payload_verification']=='PASS'
            and report['scope']=='CPU MAC processing only, no PHY, RF, or end-to-end throughput',
            'invalid MAC benchmark configuration or payload verification')
    for key in ('median_tx_fragment_packets_per_s','median_rx_reassembly_packets_per_s','median_queue_snapshots_per_s'):
        require(_positive(report[key]),f'invalid benchmark metric {key}')
    return report


def check_simulation(r,model):
    """Reconcile the default run's trace, exact SDUs, packet IDs and telemetry."""
    c=SimulationConfig()
    session=ConnectionSession(11,22,111,122,MTU,MTU)
    for key in ('passed','reliable_acknowledgement','heartbeat_healthy','credit_feedback_received',
                'quality_feedback_received','model_exercised','default_workload_checks'):
        require(r.get(key) is True,f'integrated simulation missing {key}')
    require(r['schema_version']==1 and r['scope']=='shared-clock software OFDM/TDD simulation only'
            and (r['seed'],r['snr_db'],r['cfo_hz'])==(c.seed,c.snr_db,c.cfo_hz)
            and r['session_id']==session.session_id
            and _int(r['elapsed_ns'],1,c.max_duration_ns),'invalid simulation identity/configuration')
    trace=r['trace']; msgs=default_messages(); plan=TddPlan(TddConfig(c.tdd_slot_ns,c.tdd_slot_ns,c.tdd_guard_ns))
    require(isinstance(trace,list) and 4<len(trace)<=c.max_bursts,'invalid simulation trace count')
    require(r['messages_requested']==r['messages_exact']==len(msgs),'incomplete synthetic workload')
    require(Counter(t['status'] for t in trace)==r['burst_counts']
            and Counter(t['kind'] for t in trace)==r['traffic_counts'],'trace totals mismatch')
    require([t['kind'] for t in trace[:4]]==['handshake']*4
            and [t['source'] for t in trace[:4]]==[11,22,11,22]
            and all(t['status']=='decoded' for t in trace[:4])
            and r['traffic_counts']['handshake']==4,'incomplete four-way handshake')
    ready=trace[3]['end_ns']
    before=0; seen_reverse_quality=set(); observed_erasures=set()
    all_kinds={'data','credit','quality','heartbeat','bitmap','arq_feedback','handshake'}
    for i,t in enumerate(trace):
        src=t['source']; dst=t['destination']
        require(src in NODES and dst in NODES and dst!=src and t['phy_sequence']==i
                and _int(t['packet_id'],0,2**64-1)
                and _int(t['start_ns'],before) and _int(t['end_ns'],t['start_ns']+1,r['elapsed_ns'])
                and t['status'] in ('decoded','erased','phy_miss','aborted') and t['kind'] in all_kinds,
                'invalid or overlapping burst trace')
        role=ConnectionRole.INITIATOR if src==11 else ConnectionRole.RESPONDER
        require(plan.contains_tx(role,t['start_ns'],t['end_ns']),'burst outside assigned TDD slot')
        before=t['end_ns']
        profile=t['modulation'],t['coding']
        if t['kind']!='data' or t['reason']=='retry_robust':
            require(profile==ROBUST,'control/retry did not use robust PHY')
        if t['kind']=='data':
            require(profile in model.profiles,'unknown native data profile')
            if t['reason'] in ('model_selected','model_hold'):
                require(src in seen_reverse_quality and _int(t['feedback_sequence'],1)
                        and _int(t['feedback_age_at_finish_ns'],0,66_000_000),'model decision without fresh receiver feedback')
            else:
                require(profile==ROBUST and t['feedback_sequence'] is None
                        and t['feedback_age_at_finish_ns'] is None,'invalid robust fallback')
        if t['kind']=='quality' and t['status']=='decoded': seen_reverse_quality.add(dst)
        if t['status']=='erased':
            key=(src,t['kind'])
            require(key not in observed_erasures and (t['kind']!='data' or t['policy']=='reliable'),
                    'unexpected deliberate erasure')
            observed_erasures.add(key)
    expected_erasures={(v,'data') for v in c.erase_first_reliable}|{(v,'bitmap') for v in c.erase_first_bitmap}
    require(observed_erasures==expected_erasures=={tuple(x) for x in r['erasures']},'erasure trace mismatch')
    for t in trace:
        if t['kind']=='data' and t['status']=='erased':
            require(any(x['kind']=='data' and x['source']==t['source'] and x['packet_id']==t['packet_id']
                        and x['phy_sequence']>t['phy_sequence'] and x['status']=='decoded'
                        and x['reason']=='retry_robust' for x in trace),'erased reliable packet not recovered')
    # Reconstruct every outer fragment identity from the known application
    # bytes, session, per-source message IDs and consecutive sequence space.
    rows=r['deliveries']
    require(isinstance(rows,list) and len(rows)==len(msgs),'wrong delivery record count')
    by_key={(d['source'],d['request_id']):d for d in rows}
    require(len(by_key)==len(msgs) and set(by_key)=={(m.source,m.request_id) for m in msgs},
            'missing or duplicate delivery identity')
    expected_packets={}
    sid=bytes.fromhex(session.session_id)
    for src in NODES:
        dst=22 if src==11 else 11
        ordered=sorted(((by_key[(m.source,m.request_id)],m) for m in msgs if m.source==src),
                       key=lambda x:x[0]['message_id'])
        require([d['message_id'] for d,_ in ordered]==list(range(1,len(ordered)+1)),'invalid message ID sequence')
        sequence=0
        for d,m in ordered:
            mid=d['message_id']; digest=_sha(m.payload)
            require(d['stream_id']==m.stream_id and d['policy']==m.policy.value and d['bytes']==len(m.payload)
                    and d['exact'] is True and d['expected_sha256']==d['received_sha256']==digest
                    and d['released_ns']==ready+m.release_after_ns
                    and _int(d['delivered_ns'],d['released_ns'],r['elapsed_ns'])
                    and d['latency_ns']==d['delivered_ns']-d['released_ns'],'payload or delivery metadata mismatch')
            crc=zlib.crc32(m.payload)&0xffffffff
            cap=MTU-SEQUENCED_OVERHEAD_BYTES
            first_receives=[]
            for off in range(0,len(m.payload),cap):
                sequence+=1
                f=DataFragment(sid,mid,len(m.payload),off,crc,m.payload[off:off+cap])
                p=SequencedFragment(sequence,f).to_packet(src,dst,m.stream_id,m.policy)
                key=src,p.packet_id
                require(key not in expected_packets,'unexpected packet ID collision')
                expected_packets[key]=p
                matches=[t for t in trace if t['kind']=='data' and (t['source'],t['packet_id'])==key]
                require(matches and all(t['stream_id']==m.stream_id and t['policy']==m.policy.value
                                        and t['start_ns']>=d['released_ns']
                                        and t['end_ns']-t['start_ns']==sample_airtime_ns(
                                            profile_samples((t['modulation'],t['coding']),p.wire_size),4e6)
                                        for t in matches),'packet ID, release time or airtime mismatch')
                decoded=[t['end_ns'] for t in matches if t['status']=='decoded']
                require(bool(decoded),'missing decoded fragment')
                first_receives.append(min(decoded))
            require(max(first_receives)==d['delivered_ns'],'delivery time not supported by all decoded fragments')
    require({(t['source'],t['packet_id']) for t in trace if t['kind']=='data'}==set(expected_packets),
            'unexpected data packet in trace')
    nodes=r['nodes']
    require(set(nodes)=={'11','22'},'missing peer telemetry')
    for addr in NODES:
        s=nodes[str(addr)]
        outbound=[t for t in trace if t['source']==addr and t['kind']!='handshake']
        inbound=[t for t in trace if t['destination']==addr and t['status']=='decoded']
        data=[t for t in outbound if t['kind']=='data']
        model_count=sum(t['reason'] in ('model_selected','model_hold') for t in data)
        require(s['health']=='healthy' and s['acknowledged_messages']==4 and s['pending_packets']==s['failed_messages']==0
                and _int(s['heartbeat_replies'],1) and _int(s['rtt_samples'],1)
                and _int(s['rto_ns'],50_000_000,2_000_000_000)
                and _int(s['congestion_window'],1,8) and _int(s['congestion_events'],1)
                and _int(s['queue_high_packets'],1,256) and _int(s['queue_high_bytes'],1,512*1024)
                and s['queue_backpressure']==0
                and s['admission_counts']['accepted']+s['admission_counts']['staged_after_generation']==7
                and s['admission_counts']['no_fresh_credit']>0
                and s['model_prepared']==model_count>0
                and s['robust_data_prepared']==len(data)-model_count
                and _int(s['retransmissions'],max(1,sum(t['reason']=='retry_robust' for t in data))),
                'integrated MAC peer telemetry inconsistent')
        for field,kind in (('quality_accepted','quality'),('credit_accepted','credit'),('bitmap_applied','bitmap')):
            require(_int(s[field],1,sum(t['kind']==kind for t in inbound)),f'{field} not supported by trace')
        classes=Counter('control' if t['kind']!='data' else
                        {1:'voice',2:'video',3:'interactive',4:'bulk'}[t['stream_id']] for t in outbound)
        require(Counter({k:v for k,v in s['traffic_prepared'].items() if v})==classes,
                'QoS counters do not reconcile with trace')
    return {'messages_exact':len(msgs),'reliable_messages_acknowledged':sum(s['acknowledged_messages'] for s in nodes.values()),
            'unique_data_packets':len(expected_packets),'deliberate_erasures':len(observed_erasures),
            'retransmissions_generated':sum(s['retransmissions'] for s in nodes.values()),
            'model_selected_transmissions':sum(s['model_prepared'] for s in nodes.values()),
            'bursts':len(trace),'elapsed_ns':r['elapsed_ns'],'nodes':nodes}


def run_validation(root,evidence_dir):
    root=Path(root); base=Path(evidence_dir); e=Evidence()
    source=get_source(root)
    runtime={}; tests={}
    for environment in ENVIRONMENTS:
        p=e.check(base/(environment+'.pip-check.txt'))
        require('No broken requirements found.' in p.read_text(encoding='utf-8-sig'),f'pip check failed: {environment}')
        record=e.json(base/(environment+'.runtime.json'))
        require(record['environment']==environment and record['source']==source
                and record['python'].startswith('3.12.') and record['numpy'],'wrong runtime/source evidence')
        if environment=='asdr-sdr':
            require(record['gnuradio'].startswith('3.10.') and record['uhd_import'] is True,'SDR import evidence failed')
        else:
            require(record['cuda_available'] is True and record['computation_pass'] is True
                    and all(record[k] for k in ('torch','cuda','gpu')),'CUDA computation evidence failed')
        runtime[environment]=record
        tests[environment]=check_mac_junit(base/(environment+'.junit.xml'),root,e,environment)
    model,provenance=check_model(root,e)
    benchmark=check_benchmark(e.json(base/'packet-benchmark.json'))
    simulation=check_simulation(e.json(base/'mac-simulation.json'),model)
    require(get_source(root)==source,'repository changed during validation')
    milestones={f'9.{i}':{'description':description,'status':'PASS',
                          'named_cases':{env:tests[env]['mac_modules'][module] for env in ENVIRONMENTS}}
                for i,(description,module) in enumerate(MILESTONES,1)}
    milestones['9.20']={'description':'final cumulative software evidence audit','status':'PASS',
                        'named_cases':{env:tests[env]['mac_modules'][FINAL_TEST_MODULE] for env in ENVIRONMENTS}}
    return {'schema_version':1,'passed':True,'source':source,
            'scope':'phase 0 through 9 cumulative software regression and phase 9 simulation evidence; no OTA validation',
            'milestones':milestones,'runtime':runtime,'tests':tests,'model':provenance,
            'benchmark':benchmark,'simulation':simulation,'verified_artifacts':e.files}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    capture=sub.add_parser('record-runtime')
    capture.add_argument('--environment',choices=ENVIRONMENTS,required=True)
    capture.add_argument('--root',type=Path,default=Path.cwd())
    capture.add_argument('--output',type=Path,required=True)
    audit=sub.add_parser('audit')
    audit.add_argument('--root',type=Path,default=Path.cwd())
    audit.add_argument('--evidence-dir',type=Path,required=True)
    audit.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='record-runtime':
        value=record_runtime(args.environment,args.root)
        write_new(args.output,value)
        print(json.dumps(value,indent=2))
    else:
        report=run_validation(args.root,args.evidence_dir)
        write_new(args.output,report)
        for env,result in report['tests'].items():
            print(f"{env}: {result['passed']} itemized passed, {result['skipped']} itemized skipped; "
                  f"{result['mac_named_cases']} required MAC tests executed")
            print(f"  JUnit aggregate: {result['junit_declared_tests']} reports; "
                  f"{result['junit_unitemized_reports']} not individually itemized")
        print(f"Verified artifacts: {len(report['verified_artifacts'])}")
        print('PHASE 0 TO 9 CUMULATIVE VERIFICATION: PASS')
        print('PHASE 9 SOFTWARE VALIDATION: COMPLETE')


if __name__=='__main__': main()
