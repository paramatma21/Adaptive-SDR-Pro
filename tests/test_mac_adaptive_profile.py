import hashlib
import json
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from adaptive_sdr.intelligence.compact_acm import (CompactModel,CompactTree,ROBUST,profile_samples)
from adaptive_sdr.mac.adaptive_profile import AdaptiveProfileConfig,AdaptiveProfileTransmitter
from adaptive_sdr.mac.architecture import DeliveryPolicy,MacLimits,ServiceRequest
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.channel_feedback import (ChannelFeedbackEndpoint,ChannelQualityReport,
                                              QualityMeasurement,QualityDisposition)
from adaptive_sdr.mac.connection import ConnectionEndpoint,ConnectionRole as Role
from adaptive_sdr.mac.packet import MAC_OVERHEAD_BYTES,MacPacket,PacketKind
from adaptive_sdr.mac.tdd import TddPlan,TddConfig,TddScheduledPort
from adaptive_sdr.phy.advanced_channel import WirelessChannel

MODEL_PATH=Path(__file__).resolve().parents[1]/'configs'/'phase9_compact_acm_model.json'


def data(size=128,pid=1,src=11,dst=22):
    return MacPacket(src,dst,pid,1,PacketKind.DATA,DeliveryPolicy.RELIABLE,
                     np.random.default_rng(pid).bytes(size-MAC_OVERHEAD_BYTES))


def pair(model=None,cfg=None,plan=None,rate=4e6):
    a=ConnectionEndpoint(11,22,Role.INITIATOR,MacLimits(max_pdu_bytes=1024),nonce_factory=lambda:101)
    b=ConnectionEndpoint(22,11,Role.RESPONDER,a.limits,nonce_factory=lambda:202)
    a.on_packet(b.on_packet(a.on_packet(b.on_packet(a.start(0),1),2),3),4)
    p=plan if plan is not None else TddPlan()
    ap=TddScheduledPort(p,Role.INITIATOR,11,22,a.limits,sample_rate_hz=rate)
    bp=TddScheduledPort(p,Role.RESPONDER,22,11,b.limits,sample_rate_hz=rate)
    x,y=ChannelFeedbackEndpoint(a),ChannelFeedbackEndpoint(b)
    c=AdaptiveProfileTransmitter(x,ap,model if model is not None else CompactModel.load(MODEL_PATH),cfg)
    return a,b,ap,bp,x,y,c


def report(a,x,t,sinr,seq=1,cfo=600):
    q=QualityMeasurement(round(sinr*100),round(-sinr*100),cfo)
    r=ChannelQualityReport(bytes.fromhex(a.session.session_id),seq,t,123,98,q)
    assert x.on_feedback(r.to_packet(22,11),t)==QualityDisposition.ACCEPTED


class TestAdaptiveProfile(unittest.TestCase):
    def setUp(self):
        self.model=CompactModel.load(MODEL_PATH)

    def test_model_schema_provenance_and_heldout(self):
        d=json.loads(MODEL_PATH.read_text(encoding='utf-8'))
        r=d['training']
        self.assertEqual(r['source'],'simulation')
        self.assertEqual(r['fit_split'],'train')
        self.assertGreater(r['train_groups'],r['test_groups'])
        self.assertEqual(r['candidate_trials'],(r['train_groups']+r['test_groups'])*len(self.model.buckets)*len(self.model.profiles))
        self.assertEqual(r['heldout_decisions'],r['test_groups']*len(self.model.buckets))
        self.assertLessEqual(r['heldout_crc_successes'],r['heldout_decisions'])
        self.assertGreaterEqual(len(r['heldout_profiles']),3)
        self.assertEqual(CompactModel.from_dict(self.model.to_dict()),self.model)
        wrong=self.model.to_dict();wrong['feature_names']=['phase8']
        with self.assertRaises(ValueError): CompactModel.from_dict(wrong)
        bad=replace(self.model.trees[0],lower=self.model.trees[0].lower)
        with self.assertRaises(ValueError): replace(bad,samples=(0,)*len(bad.samples))
        with self.assertRaises(ValueError): self.model.scores(QualityMeasurement(0,0,0),0,4e6)

    def test_exact_airtime_formula_all_candidates(self):
        _,_,ap,_,_,_,_=pair()
        for p in self.model.profiles:
            for size in (37,128,512,1024):
                self.assertEqual(ap.port.encode(data(size),1,*p).size,profile_samples(p,size))
        empty=MacPacket(11,22,1,0,PacketKind.CONTROL,DeliveryPolicy.BEST_EFFORT,b'')
        self.assertEqual(ap.port.encode(empty,1,*ROBUST).size,profile_samples(ROBUST,empty.wire_size))

    def test_low_high_quality_and_fec_switch(self):
        a,b,ap,bp,x,y,c=pair()
        report(a,x,4,10)
        low=c.prepare(data(pid=1),1,4)
        self.assertEqual(low.decision.profile,ROBUST)
        self.assertEqual(low.decision.reason,'model_selected')
        now=low.burst.reservation.end_ns+22_000_000
        report(a,x,now,30,2)
        high=c.prepare(data(pid=2),2,now)
        self.assertNotEqual(high.decision.profile,low.decision.profile)
        self.assertEqual(high.decision.coding,'none')
        self.assertLess(high.decision.sample_count,low.decision.sample_count)
        self.assertGreaterEqual(high.decision.predicted_success,.9)
        self.assertEqual(c.snapshot().switches,1)
        self.assertEqual(high.burst.packet,data(pid=2))
        self.assertEqual(high.decision.report_sequence,2)

    def test_fallback_missing_stale_unsupported_context_and_retry(self):
        a,b,ap,bp,x,y,c=pair()
        missing=c.prepare(data(),1,4)
        self.assertEqual(missing.decision.reason,'no_fresh_feedback')
        self.assertIsNone(missing.decision.predicted_success)
        report(a,x,10_000_000,30)
        retry=c.prepare(data(),2,10_000_000,retry=True)
        self.assertEqual(retry.decision.reason,'retry_robust')
        self.assertEqual(retry.burst.packet,missing.burst.packet)
        stale=c.prepare(data(),3,76_000_001)
        self.assertEqual(stale.decision.reason,'no_fresh_feedback')
        a,b,ap,bp,x,y,c=pair(rate=2e6)
        report(a,x,4,30)
        self.assertEqual(c.prepare(data(),1,4).decision.reason,'no_supported_model_candidate')
        a,b,ap,bp,x,y,c=pair(cfg=AdaptiveProfileConfig(min_groups=1000))
        report(a,x,4,30)
        self.assertEqual(c.prepare(data(),1,4).decision.profile,ROBUST)

    def test_predict_finish_expiry_and_oversize(self):
        a,b,ap,bp,x,y,c=pair()
        report(a,x,4,30)
        for i in range(5): ap.scheduler.reserve(40000,4e6,4)
        late=c.prepare(data(),1,4)
        self.assertGreater(late.burst.reservation.end_ns,66_000_004)
        self.assertEqual(late.decision.profile,ROBUST)
        self.assertIsNone(late.decision.report_sequence)
        a,b,ap,bp,x,y,c=pair(plan=TddPlan(TddConfig(1,1,1)))
        with self.assertRaisesRegex(ValueError,'cannot fit'): c.prepare(data(),1,4)
        self.assertEqual(ap.scheduler.snapshot(4).reservations,0)

    def test_control_binding_and_reset(self):
        a,b,ap,bp,x,y,c=pair()
        report(a,x,4,30)
        ctrl=MacPacket(11,22,1,0,PacketKind.CONTROL,DeliveryPolicy.BEST_EFFORT,b'')
        result=c.prepare(ctrl,1,4)
        self.assertEqual(result.decision.profile,ROBUST)
        self.assertEqual(result.decision.reason,'control')
        self.assertEqual(c.snapshot().control_prepared,1)
        with self.assertRaises(ValueError): AdaptiveProfileTransmitter(x,bp,self.model)
        with self.assertRaises(ValueError): c.prepare(data(dst=33),2,4)
        with self.assertRaises(ValueError): c.prepare(data(size=1025),2,4)
        a.reset(5)
        with self.assertRaisesRegex(ValueError,'closed'): c.prepare(data(),2,5)

    def test_real_tdd_feedback_drives_data_profile_switch(self):
        a,b,ap,bp,x,y,c=pair()
        t=4; chosen=[]
        for j,snr in enumerate((10,30)):
            probe=c.prepare(data(pid=20+j),20+j,t,retry=True).burst
            rr=probe.reservation
            iq=WirelessChannel(snr_db=snr,cfo_hz=600,seed=80+j).apply(probe.iq)
            got=bp.receive(iq,.01,rr.start_ns,rr.end_ns)
            self.assertEqual(len(got.accepted),1)
            t=rr.end_ns
            self.assertTrue(y.observe_rx(bp,got,iq,t))
            feedback=y.prepare_feedback(bp,100+j,t)
            rr=feedback.reservation
            got=ap.receive(feedback.iq,.01,rr.start_ns,rr.end_ns)
            self.assertEqual(x.on_feedback(got.accepted[0].packet,rr.end_ns),QualityDisposition.ACCEPTED)
            pkt=data(pid=30+j)
            out=c.prepare(pkt,30+j,rr.end_ns)
            rr=out.burst.reservation
            self.assertIsNotNone(out.decision.report_sequence)
            chosen.append(out.decision.profile)
            iq=WirelessChannel(snr_db=snr,cfo_hz=600,seed=95+j).apply(out.burst.iq)
            got=bp.receive(iq,.01,rr.start_ns,rr.end_ns)
            self.assertEqual(len(got.accepted),1)
            self.assertEqual(got.accepted[0].packet,pkt)
            self.assertEqual((got.accepted[0].phy.header.modulation,got.accepted[0].phy.header.coding),out.decision.profile)
            t=rr.end_ns+2_000_000
        self.assertNotEqual(chosen[0],chosen[1])
        self.assertEqual(chosen[0][1],'repetition')
        self.assertEqual(chosen[1][1],'none')

    def test_switch_preserves_reliable_mac_and_bitmap_ack(self):
        a,b,ap,bp,x,y,c=pair()
        arq_a=AdaptiveTimeoutEndpoint(a,bitmap_config=BitmapAckConfig(64,1,5_000_000))
        arq_b=AdaptiveTimeoutEndpoint(b,bitmap_config=BitmapAckConfig(64,1,5_000_000))
        report(a,x,4,30)
        payload=b'live video test bytes'
        pkt,=arq_a.submit(ServiceRequest(1,1,payload,DeliveryPolicy.RELIABLE,4),4).update.outbound
        tx=c.prepare(pkt,1,4).burst
        rr=tx.reservation
        item,=bp.receive(tx.iq,.01,rr.start_ns,rr.end_ns).accepted
        self.assertEqual(item.packet,pkt)
        result=arq_b.on_data(item.packet,rr.end_ns)
        self.assertEqual(result.data.received.message.indication.payload,payload)
        ack,=result.data.feedback
        rev=bp.prepare(ack,2,*ROBUST,rr.end_ns)
        r=rev.reservation
        item,=ap.receive(rev.iq,.01,r.start_ns,r.end_ns).accepted
        arq_a.on_feedback(item.packet,r.end_ns)
        self.assertEqual(arq_a.snapshot(r.end_ns).bitmap.window.arq.acknowledged_messages,1)


if __name__=='__main__': unittest.main()
