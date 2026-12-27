import unittest
from dataclasses import replace

import numpy as np

from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, ServiceRequest
from adaptive_sdr.mac.adaptive_timeout import AdaptiveTimeoutEndpoint
from adaptive_sdr.mac.bitmap_ack import BitmapAckConfig
from adaptive_sdr.mac.channel_feedback import (
    ChannelFeedbackConfig, ChannelFeedbackEndpoint, ChannelQualityReport,
    QualityMeasurement, QualityDisposition as D, TrainingQualityEstimator,
    QUALITY_BODY_BYTES, QUALITY_PDU_BYTES, is_quality_feedback)
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole as Role
from adaptive_sdr.mac.packet import MacPacket, MacPacketCodec, PacketKind
from adaptive_sdr.mac.tdd import TddPlan, TddScheduledPort
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter


def endpoints(mtu=128):
    a=ConnectionEndpoint(11,22,Role.INITIATOR,MacLimits(max_pdu_bytes=mtu),
                         nonce_factory=iter((101,102)).__next__)
    b=ConnectionEndpoint(22,11,Role.RESPONDER,MacLimits(max_pdu_bytes=mtu),
                         nonce_factory=iter((201,202)).__next__)
    a.on_packet(b.on_packet(a.on_packet(b.on_packet(a.start(0),1),2),3),4)
    return a,b


def packet(src=11,dst=22,pid=7,kind=PacketKind.DATA):
    return MacPacket(src,dst,pid,1,kind,DeliveryPolicy.BEST_EFFORT,b"voice samples")


def pair(cfg=None):
    a,b=endpoints()
    p=TddPlan()
    ports=(TddScheduledPort(p,Role.INITIATOR,11,22,a.limits),
           TddScheduledPort(p,Role.RESPONDER,22,11,b.limits))
    return a,b,ChannelFeedbackEndpoint(a,cfg),ChannelFeedbackEndpoint(b,cfg),*ports


def transport(tx,rx,pkt,t,seq=0,snr=35):
    burst=tx.prepare(pkt,seq,"QPSK","repetition",t)
    rr=burst.reservation
    iq=WirelessChannel(sample_rate=4e6,snr_db=snr,seed=100+seq).apply(burst.iq)
    result=rx.receive(iq,.001,rr.start_ns,rr.end_ns)
    assert len(result.accepted)==1 and result.accepted[0].packet==pkt
    return result,iq,rr.end_ns


class TestChannelFeedback(unittest.TestCase):
    def test_wire_and_optional_snr(self):
        for snr in (None,2100):
            r=ChannelQualityReport(b"x"*16,1,123,438,4,QualityMeasurement(1800,-1800,-321,snr))
            self.assertEqual(len(r.encode()),QUALITY_BODY_BYTES)
            self.assertEqual(ChannelQualityReport.decode(r.encode()),r)
            p=r.to_packet(22,11)
            self.assertEqual(p.wire_size,QUALITY_PDU_BYTES)
            self.assertTrue(is_quality_feedback(p))
            self.assertEqual(ChannelQualityReport.from_packet(MacPacketCodec().decode(MacPacketCodec().encode(p))),r)
            self.assertEqual(r.quality.sinr_db,18.)
            self.assertAlmostEqual(r.quality.training_evm_rms,10**(-.9))
            self.assertEqual(r.quality.snr_db,None if snr is None else 21.)
        self.assertFalse(is_quality_feedback(packet()))

    def test_malformed_wire_and_identity(self):
        r=ChannelQualityReport(b"x"*16,1,123,438,4,QualityMeasurement(1800,-1800,-3))
        body=r.encode()
        for i,v in ((0,0),(4,2),(5,2),(7,1),(52,1)):
            bad=bytearray(body); bad[i]=v
            with self.subTest(i=i), self.assertRaises(ValueError):
                ChannelQualityReport.decode(bytes(bad))
        for bad in (body[:-1],body+b"x",bytearray(body)):
            with self.assertRaises(ValueError): ChannelQualityReport.decode(bad)
        p=r.to_packet(22,11)
        for bad in (replace(p,packet_id=p.packet_id^1),replace(p,stream_id=1),replace(p,policy=DeliveryPolicy.RELIABLE),replace(p,kind=PacketKind.DATA)):
            with self.assertRaises(ValueError): ChannelQualityReport.from_packet(bad)
        with self.assertRaises(ValueError): r.to_packet(22,2**32-1)
        with self.assertRaises(ValueError): QualityMeasurement(100,-100,0,99)
        with self.assertRaises(ValueError): QualityMeasurement(15001,-100,0)
        with self.assertRaises(ValueError): replace(r,sequence=0)

    def test_estimation_flat_awgn_and_calibrated_snr(self):
        x=AdvancedOFDMTransmitter().training().ravel()
        e=TrainingQualityEstimator()
        for snr in (12,25,36):
            rng=np.random.default_rng(111)
            gain=.7+.3j
            sigma=np.sqrt(np.mean(abs(x*gain)**2)/10**(snr/10)/2)
            noise=sigma*(rng.normal(size=160)+1j*rng.normal(size=160))
            cal=sigma*(rng.normal(size=4096)+1j*rng.normal(size=4096))
            y=(gain*x+noise)*np.exp(2j*np.pi*1200*np.arange(160)/4e6)
            y=np.r_[np.zeros(9,complex),y,np.ones(10)]
            q=e.estimate(y,9,1200,4e6,cal)
            self.assertLess(abs(q.snr_db-snr),1.5)
            self.assertLess(abs(q.sinr_db-snr),2.)
            self.assertLess(abs(q.training_evm_db+snr),2.)
            self.assertEqual(q.cfo_hz,1200)
            self.assertIsNone(e.estimate(y,9,1200,4e6).snr_db)
        self.assertIsNone(e.estimate(np.zeros(160),0,0,4e6))
        with self.assertRaises(ValueError): e.estimate(np.zeros(159),0,0,4e6)

    def test_config_session_and_mtu(self):
        with self.assertRaises(ValueError): ChannelFeedbackConfig(0,1)
        with self.assertRaises(ValueError): ChannelFeedbackConfig(10,10)
        a=ConnectionEndpoint(11,22,Role.INITIATOR)
        with self.assertRaises(ValueError): ChannelFeedbackEndpoint(a)
        a,b=endpoints(QUALITY_PDU_BYTES-1)
        with self.assertRaises(ValueError): ChannelFeedbackEndpoint(a)
        a,b=endpoints(QUALITY_PDU_BYTES)
        self.assertTrue(ChannelFeedbackEndpoint(a).snapshot(4).active)

    def test_report_roundtrip_real_bidirectional_tdd(self):
        a,b,x,y,ap,bp=pair()
        t=4
        for sender,receiver,outgoing,incoming,pkt in ((ap,bp,x,y,packet()),(bp,ap,y,x,packet(22,11,8))):
            rx,iq,t=transport(sender,receiver,pkt,t,7)
            self.assertTrue(incoming.observe_rx(receiver,rx,iq,t))
            fb=incoming.prepare_feedback(receiver,99,t)
            self.assertEqual(fb.modulation,"BPSK")
            self.assertEqual(fb.coding,"repetition")
            rr=fb.reservation
            self.assertTrue(sender.scheduler.plan.contains_rx(sender.scheduler.role,rr.start_ns,rr.end_ns))
            q=sender.receive(fb.iq,.001,rr.start_ns,rr.end_ns)
            self.assertEqual(len(q.accepted),1)
            t=rr.end_ns
            p=q.accepted[0].packet
            self.assertTrue(is_quality_feedback(p))
            self.assertEqual(outgoing.on_feedback(p,t),D.ACCEPTED)
            received=outgoing.latest(t)
            self.assertEqual(received.report.data_packet_id,pkt.packet_id)
            self.assertEqual(received.report.phy_sequence,7)
            self.assertLessEqual(received.age_ns(t),22_000_000)
            self.assertIsNone(received.report.quality.snr_db)
            self.assertGreater(received.report.quality.sinr_db,20)
            self.assertFalse(outgoing.observe_rx(sender,q,fb.iq,t)) # no feedback loop
        self.assertEqual(x.snapshot(t).accepted,1)
        self.assertEqual(y.snapshot(t).accepted,1)

    def test_coalescing_pacing_and_expiration(self):
        cfg=ChannelFeedbackConfig(2_000_000,66_000_000)
        a,b,x,y,ap,bp=pair(cfg)
        rx,iq,t=transport(ap,bp,packet(pid=1),4,1)
        self.assertTrue(y.observe_rx(bp,rx,iq,t))
        self.assertFalse(y.observe_rx(bp,rx,iq,t))
        rx,iq,t=transport(ap,bp,packet(pid=2),t,2)
        self.assertTrue(y.observe_rx(bp,rx,iq,t))
        f=ChannelQualityReport.from_packet(y.poll(t))
        self.assertEqual(f.data_packet_id,2)
        self.assertEqual(y.snapshot(t).coalesced,1)
        rx,iq,t2=transport(ap,bp,packet(pid=3),t,3)
        self.assertTrue(y.observe_rx(bp,rx,iq,t2))
        self.assertLess(t2,t+cfg.min_interval_ns)
        self.assertIsNone(y.poll(t2))
        self.assertEqual(ChannelQualityReport.from_packet(y.poll(t+cfg.min_interval_ns)).sequence,2)
        rx,iq,t3=transport(ap,bp,packet(pid=4),t+cfg.min_interval_ns+1,4)
        self.assertTrue(y.observe_rx(bp,rx,iq,t3))
        self.assertIsNone(y.poll(t3+cfg.max_age_ns+1))
        self.assertEqual(y.snapshot(t3+cfg.max_age_ns+1).expired_pending,1)

    def test_replay_stale_future_wrong_address_session_and_expiry(self):
        a,b,x,y,ap,bp=pair(ChannelFeedbackConfig(1,100))
        sid=bytes.fromhex(a.session.session_id)
        r=ChannelQualityReport(sid,1,10,3,4,QualityMeasurement(1500,-1500,0))
        p=r.to_packet(22,11)
        self.assertEqual(x.on_feedback(p,10),D.ACCEPTED)
        self.assertEqual(x.on_feedback(p,11),D.REPLAY)
        self.assertEqual(x.on_feedback(replace(r,sequence=2).to_packet(22,11),12),D.REPLAY)
        self.assertEqual(x.on_feedback(replace(r,sequence=2,measured_ns=14).to_packet(22,11),13),D.INVALID)
        self.assertEqual(x.on_feedback(replace(r,sequence=2,measured_ns=13).to_packet(33,11),13),D.INVALID)
        self.assertEqual(x.on_feedback(replace(r,sequence=2,measured_ns=13,session_id=b"z"*16).to_packet(22,11),13),D.INVALID)
        self.assertIsNotNone(x.latest(110))
        self.assertIsNone(x.latest(111))
        self.assertEqual(x.on_feedback(replace(r,sequence=2,measured_ns=11).to_packet(22,11),112),D.STALE)
        self.assertEqual(x.on_feedback(replace(r,sequence=3,measured_ns=112).to_packet(22,11),112),D.ACCEPTED)
        with self.assertRaises(ValueError): x.latest(111)
        a.reset(113)
        self.assertEqual(x.on_feedback(p,113),D.CLOSED)
        self.assertFalse(x.snapshot(113).active)
        self.assertIsNone(x.latest(113))

    def test_congested_feedback_not_sent_past_deadline(self):
        a,b,x,y,ap,bp=pair(ChannelFeedbackConfig(1,15_000_000))
        rx,iq,t=transport(ap,bp,packet(),4)
        self.assertTrue(y.observe_rx(bp,rx,iq,t))
        # Reserve several complete responder slots with existing traffic.
        bp.scheduler.reserve(40000,4e6,t)
        bp.scheduler.reserve(40000,4e6,t)
        self.assertIsNone(y.prepare_feedback(bp,99,t))
        self.assertEqual(y.snapshot(t).missed_deadline,1)
        self.assertFalse(y.snapshot(t).pending)

    def test_quality_control_and_bitmap_ack_coexist(self):
        a,b,x,y,ap,bp=pair()
        arq_a=AdaptiveTimeoutEndpoint(a,bitmap_config=BitmapAckConfig(64,1,5_000_000))
        arq_b=AdaptiveTimeoutEndpoint(b,bitmap_config=BitmapAckConfig(64,1,5_000_000))
        t=4
        payload=b"live audio"
        req=ServiceRequest(1,1,payload,DeliveryPolicy.RELIABLE,t)
        data,=arq_a.submit(req,t).update.outbound
        rx,iq,t=transport(ap,bp,data,t,1)
        self.assertTrue(y.observe_rx(bp,rx,iq,t))
        delivered=arq_b.on_data(rx.accepted[0].packet,t)
        self.assertEqual(delivered.data.received.message.indication.payload,payload)
        ack,=delivered.data.feedback
        feedback=y.prepare_feedback(bp,2,t)
        rr=feedback.reservation
        got,=ap.receive(feedback.iq,.001,rr.start_ns,rr.end_ns).accepted
        self.assertTrue(is_quality_feedback(got.packet))
        self.assertEqual(x.on_feedback(got.packet,rr.end_ns),D.ACCEPTED)
        # A quality report is not an ACK. The reliable DATA remains pending.
        self.assertEqual(len(arq_a.snapshot(rr.end_ns).bitmap.window.arq.pending_packets),1)
        rx,iq,t=transport(bp,ap,ack,rr.end_ns,3)
        self.assertFalse(is_quality_feedback(rx.accepted[0].packet))
        arq_a.on_feedback(rx.accepted[0].packet,t)
        self.assertEqual(arq_a.snapshot(t).bitmap.window.arq.acknowledged_messages,1)
        self.assertIsNotNone(x.latest(t))

    def test_feedback_loss_and_newer_measurement(self):
        a,b,x,y,ap,bp=pair()
        rx,iq,t=transport(ap,bp,packet(pid=1),4,1)
        self.assertTrue(y.observe_rx(bp,rx,iq,t))
        lost=y.poll(t)
        self.assertEqual(ChannelQualityReport.from_packet(lost).sequence,1)
        self.assertIsNone(x.latest(t))
        self.assertIsNone(y.poll(t+2_000_000)) # no best-effort retry
        rx,iq,t=transport(ap,bp,packet(pid=2),t+2_000_000,2)
        self.assertTrue(y.observe_rx(bp,rx,iq,t))
        newer=y.poll(t)
        self.assertEqual(x.on_feedback(newer,t),D.ACCEPTED)
        self.assertEqual(x.latest(t).report.sequence,2)
        self.assertEqual(x.on_feedback(lost,t),D.REPLAY)

    def test_control_and_wrong_buffer_or_port(self):
        a,b,x,y,ap,bp=pair()
        rx,iq,t=transport(ap,bp,packet(kind=PacketKind.CONTROL),4)
        self.assertFalse(y.observe_rx(bp,rx,iq,t))
        self.assertIsNone(y.poll(t))
        with self.assertRaises(ValueError): y.observe_rx(bp,rx,iq[:-1],t)
        with self.assertRaises(ValueError): y.observe_rx(ap,rx,iq,t)
        with self.assertRaises(ValueError): y.prepare_feedback(ap,0,t)


if __name__=="__main__":
    unittest.main()
