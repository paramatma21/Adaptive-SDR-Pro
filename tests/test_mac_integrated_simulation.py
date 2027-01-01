"""Phase 9.19: actual two-node OFDM simulation, including all MAC controls."""
from dataclasses import replace
from pathlib import Path
import unittest

from adaptive_sdr.intelligence.compact_acm import CompactModel, ROBUST
from adaptive_sdr.mac.architecture import DeliveryPolicy as D
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.integrated_simulation import (
    SimulationConfig, SimulationMessage, default_messages, run_simulation,
)
from adaptive_sdr.mac.tdd import TddConfig, TddPlan

MODEL=CompactModel.load(Path(__file__).resolve().parents[1]/'configs'/'phase9_compact_acm_model.json')


class TestIntegratedSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=run_simulation(MODEL)

    def test_all_layers_loss_recovery_and_exact_delivery(self):
        r=self.report
        self.assertTrue(r['passed'])
        self.assertTrue(r['default_workload_checks'])
        self.assertEqual(r['messages_requested'],14)
        self.assertEqual(r['messages_exact'],14)
        self.assertTrue(r['reliable_acknowledgement'])
        self.assertTrue(r['heartbeat_healthy'])
        self.assertTrue(r['quality_feedback_received'])
        self.assertTrue(r['model_exercised'])
        self.assertEqual(r['erasures'],[[11,'data'],[22,'bitmap'],[22,'data']])
        self.assertEqual(r['burst_counts']['erased'],3)
        self.assertEqual(r['traffic_counts']['handshake'],4)
        for label in ('heartbeat','credit','quality','data','bitmap','arq_feedback'):
            self.assertGreater(r['traffic_counts'][label],0)
        for node,s in r['nodes'].items():
            self.assertEqual(s['health'],'healthy')
            self.assertGreater(s['heartbeat_replies'],0)
            self.assertEqual(s['acknowledged_messages'],4)
            self.assertEqual(s['pending_packets'],0)
            self.assertEqual(s['failed_messages'],0)
            self.assertGreater(s['retransmissions'],0)
            self.assertGreater(s['bitmap_applied'],0)
            self.assertGreater(s['rtt_samples'],0)
            self.assertGreater(s['quality_accepted'],0)
            self.assertGreater(s['credit_accepted'],0)
            self.assertGreater(s['model_prepared'],0)
            self.assertGreater(s['congestion_events'],0)
            self.assertGreater(s['admission_counts']['no_fresh_credit'],0)
            self.assertEqual(s['queue_backpressure'],0)
            self.assertLessEqual(s['queue_high_packets'],256)
            for label in ('voice','video','interactive','bulk','control'):
                self.assertGreater(s['traffic_prepared'][label],0)
        self.assertTrue(all(v['exact'] and v['expected_sha256']==v['received_sha256']
                            and v['latency_ns']>=0 for v in r['deliveries']))
        self.assertEqual(len({(v['source'],v['message_id']) for v in r['deliveries']}),14)

    def test_all_bursts_timed_and_control_and_retries_robust(self):
        trace=self.report['trace']; plan=TddPlan(TddConfig(10_000_000,10_000_000,500_000))
        self.assertEqual([x['phy_sequence'] for x in trace],list(range(len(trace))))
        self.assertTrue(all(a['end_ns']<=b['start_ns'] for a,b in zip(trace,trace[1:])))
        self.assertEqual({t['source'] for t in trace if t['kind']=='data'},{11,22})
        self.assertTrue(any(t['reason']=='model_selected' for t in trace))
        self.assertTrue(any(t['reason']=='retry_robust' for t in trace))
        for t in trace:
            role=ConnectionRole.INITIATOR if t['source']==11 else ConnectionRole.RESPONDER
            self.assertTrue(plan.contains_tx(role,t['start_ns'],t['end_ns']))
            if t['kind']!='data' or t['reason']=='retry_robust':
                self.assertEqual((t['modulation'],t['coding']),ROBUST)
            if t['reason'] in ('model_selected','model_hold'):
                self.assertIsNotNone(t['feedback_sequence'])
                self.assertLessEqual(t['feedback_age_at_finish_ns'],66_000_000)
        for erasure in (t for t in trace if t['status']=='erased' and t['kind']=='data'):
            self.assertTrue(any(t['source']==erasure['source'] and t['packet_id']==erasure['packet_id']
                                and t['status']=='decoded' and t['reason']=='retry_robust'
                                and t['phy_sequence']>erasure['phy_sequence'] for t in trace))

    def test_bounded_incomplete_run_is_not_pass(self):
        report=run_simulation(MODEL,config=SimulationConfig(max_bursts=4))
        self.assertFalse(report['passed'])
        self.assertFalse(report['reliable_acknowledgement'])
        self.assertEqual(report['messages_exact'],0)
        self.assertEqual(len(report['trace']),4)

    def test_inputs_and_custom_workload(self):
        for bad in (dict(seed=-1),dict(snr_db=float('nan')),dict(max_bursts=3),
                    dict(erase_first_reliable=(11,11)),dict(erase_first_bitmap=(99,))):
            with self.assertRaises(ValueError): SimulationConfig(**bad)
        with self.assertRaises(ValueError): SimulationMessage(33,1,1,b'x',D.RELIABLE)
        with self.assertRaises(ValueError): replace(default_messages()[0],release_after_ns=-1)
        with self.assertRaises(ValueError): run_simulation(MODEL,messages=(default_messages()[0],)*2)
        msgs=(SimulationMessage(11,1,4,b'hello',D.RELIABLE),SimulationMessage(22,1,1,b'voice',D.BEST_EFFORT))
        r=run_simulation(MODEL,msgs,SimulationConfig(erase_first_reliable=(),erase_first_bitmap=()))
        self.assertTrue(r['passed'])
        self.assertEqual(r['messages_exact'],2)
        self.assertEqual(r['erasures'],[])
        self.assertEqual(r['nodes'][11]['acknowledged_messages'],1)
        self.assertEqual(r['nodes'][22]['acknowledged_messages'],0)


if __name__=='__main__': unittest.main()
