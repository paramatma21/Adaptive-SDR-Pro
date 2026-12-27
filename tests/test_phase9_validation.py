"""Final audit tests: actual MAC simulation, synthetic runtime/JUnit fixtures.

Fixtures validate rejection logic; they are not Windows or GPU evidence.
"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from adaptive_sdr.intelligence.compact_acm import CompactModel
from adaptive_sdr.mac.integrated_simulation import run_simulation
from adaptive_sdr.mac.phase9_validation import (
    ENVIRONMENTS, MILESTONES, FINAL_TEST_MODULE, MODEL_PATH, check_benchmark,
    check_mac_junit, check_simulation, expected_tests, run_validation, write_new,
)
from adaptive_sdr.intelligence.phase8_validation import Evidence
from test_phase8_validation import MODULES

ROOT=Path(__file__).resolve().parents[1]
SOURCE={'branch':'develop','commit':'a'*40,'clean':True}
BENCHMARK={'workload':{'messages_per_trial':300,'packets_per_message':16,
                       'queue_packets':64,'queue_snapshots_per_trial':1200,'repeats':5},
           'payload_verification':'PASS','scope':'CPU MAC processing only, no PHY, RF, or end-to-end throughput',
           'median_tx_fragment_packets_per_s':1000.,'median_rx_reassembly_packets_per_s':2000.,
           'median_queue_snapshots_per_s':3000.}


def junit(path,environment):
    s=ET.Element('testsuite')
    for module in (*MODULES,'test_contracts','test_reed_solomon','test_fast_sync'):
        ET.SubElement(s,'testcase',classname='tests.'+module,name='test_fixture')
    for kind in ('ann','cnn','rnn'):
        c=ET.SubElement(s,'testcase',classname='tests.test_inference_engine.TestNativeInference',
                        name='test_'+kind+'_native_cpu_and_optional_cuda')
        if environment=='asdr-sdr': ET.SubElement(c,'skipped',message='optional torch unavailable')
    for mod in [m for _,m in MILESTONES]+[FINAL_TEST_MODULE]:
        for cls,name in sorted(expected_tests(ROOT,mod)):
            ET.SubElement(s,'testcase',classname='tests.'+mod+('.'+cls if cls else ''),name=name)
    s.attrib.update(tests=str(len(s)+68),failures='0',errors='0',
                    skipped='3' if environment=='asdr-sdr' else '0')
    ET.ElementTree(s).write(path,encoding='utf-8',xml_declaration=True)


def save(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')


def fixture(base,simulation):
    for env in ENVIRONMENTS:
        (base/(env+'.pip-check.txt')).write_text('No broken requirements found.\n',encoding='utf-8')
        runtime={'environment':env,'source':SOURCE,'python':'3.12.9','numpy':'1.26.4','system':'fixture'}
        if env=='asdr-sdr': runtime.update(gnuradio='3.10.12.0',uhd_import=True,uhd_version='fixture')
        else: runtime.update(cuda_available=True,computation_pass=True,torch='fixture',cuda='fixture',gpu='fixture')
        save(base/(env+'.runtime.json'),runtime)
        junit(base/(env+'.junit.xml'),env)
    save(base/'mac-simulation.json',simulation)
    save(base/'packet-benchmark.json',BENCHMARK)


class TestPhase9Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=CompactModel.load(ROOT/MODEL_PATH)
        cls.simulation=json.loads(json.dumps(run_simulation(cls.model)))
        assert cls.simulation['passed']

    def test_full_audit_with_actual_simulation_and_fixture_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); fixture(base,self.simulation)
            with patch('adaptive_sdr.mac.phase9_validation.get_source',return_value=SOURCE):
                report=run_validation(ROOT,base)
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['milestones']),20)
            self.assertTrue(all(m['status']=='PASS' for m in report['milestones'].values()))
            self.assertEqual(report['simulation']['messages_exact'],14)
            self.assertEqual(report['simulation']['reliable_messages_acknowledged'],8)
            for env in ENVIRONMENTS:
                self.assertGreaterEqual(report['tests'][env]['mac_named_cases'],200)
                self.assertEqual(report['tests'][env]['junit_unitemized_reports'],68)
            self.assertEqual(report['tests']['asdr-sdr']['skipped'],3)
            self.assertEqual(report['tests']['asdr-ai']['skipped'],0)

    def test_required_mac_junit_fail_skip_or_missing_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cases.xml'
            for mode in ('missing','skipped','failure'):
                junit(path,'asdr-ai')
                tree=ET.parse(path); suite=tree.getroot()
                c=next(x for x in suite if 'test_mac_flow_control' in x.get('classname',''))
                if mode=='missing':
                    suite.remove(c); suite.set('tests',str(int(suite.get('tests'))-1))
                elif mode=='skipped':
                    ET.SubElement(c,'skipped',message='fixture'); suite.set('skipped','1')
                else:
                    ET.SubElement(c,'failure',message='fixture'); suite.set('failures','1')
                tree.write(path,encoding='utf-8')
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    check_mac_junit(path,ROOT,Evidence(),'asdr-ai')

    def test_native_ai_skip_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'cases.xml'
            junit(path,'asdr-sdr')
            with self.assertRaisesRegex(ValueError,'AI native test missing'):
                check_mac_junit(path,ROOT,Evidence(),'asdr-ai')

    def test_simulation_tampering_rejected(self):
        variants=[]
        r=deepcopy(self.simulation); r['deliveries'][0]['received_sha256']='0'*64; variants.append(r)
        r=deepcopy(self.simulation); r['deliveries'][0]['delivered_ns']+=1; r['deliveries'][0]['latency_ns']+=1; variants.append(r)
        r=deepcopy(self.simulation); r['trace'][1]['start_ns']=0; variants.append(r)
        r=deepcopy(self.simulation); next(t for t in r['trace'] if t['kind']=='data')['packet_id']^=1; variants.append(r)
        r=deepcopy(self.simulation); next(t for t in r['trace'] if t['reason']=='model_selected')['feedback_age_at_finish_ns']=66_000_001; variants.append(r)
        r=deepcopy(self.simulation); r['nodes']['11']['acknowledged_messages']=3; variants.append(r)
        for i,report in enumerate(variants):
            with self.subTest(case=i), self.assertRaises(ValueError):
                check_simulation(report,self.model)

    def test_source_runtime_dependency_and_benchmark_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            with patch('adaptive_sdr.mac.phase9_validation.get_source',return_value=SOURCE):
                for mode in ('source','cuda','pip','benchmark'):
                    fixture(base,self.simulation)
                    if mode=='source':
                        p=base/'asdr-sdr.runtime.json'; r=json.loads(p.read_text()); r['source']['commit']='b'*40; save(p,r)
                    elif mode=='cuda':
                        p=base/'asdr-ai.runtime.json'; r=json.loads(p.read_text()); r['computation_pass']=False; save(p,r)
                    elif mode=='pip':
                        (base/'asdr-ai.pip-check.txt').write_text('broken requirement',encoding='utf-8')
                    else:
                        save(base/'packet-benchmark.json',{**BENCHMARK,'median_tx_fragment_packets_per_s':0})
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        run_validation(ROOT,base)

    def test_benchmark_and_no_overwrite(self):
        for metric in (0,-1,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):
                check_benchmark({**BENCHMARK,'median_queue_snapshots_per_s':metric})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.json'
            write_new(path,{'passed':True})
            with self.assertRaises(FileExistsError): write_new(path,{'passed':False})
            self.assertTrue(json.loads(path.read_text())['passed'])


if __name__=='__main__': unittest.main()
