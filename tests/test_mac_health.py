from dataclasses import replace
import unittest

from adaptive_sdr.mac.addressing import AddressedMacPort
from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits
from adaptive_sdr.mac.connection import ConnectionEndpoint, ConnectionRole
from adaptive_sdr.mac.health import (
    ConnectionHealthMonitor, HealthConfig, HealthState, HeartbeatKind,
    HeartbeatMessage, HEARTBEAT_BODY_BYTES, HEARTBEAT_PDU_BYTES)
from adaptive_sdr.mac.packet import MacPacketCodec
from adaptive_sdr.phy.advanced_channel import WirelessChannel


def endpoints():
    a=ConnectionEndpoint(11,22,ConnectionRole.INITIATOR,MacLimits(max_pdu_bytes=384),
                         nonce_factory=iter((100,101)).__next__)
    b=ConnectionEndpoint(22,11,ConnectionRole.RESPONDER,MacLimits(max_pdu_bytes=320),
                         nonce_factory=iter((200,201)).__next__)
    return a,b


def establish(a,b,t=0):
    request=a.start(t)
    response=b.on_packet(request,t+1)
    confirmation=a.on_packet(response,t+2)
    ready=b.on_packet(confirmation,t+3)
    a.on_packet(ready,t+4)


def monitors(config=None):
    a,b=endpoints()
    establish(a,b)
    config=config or HealthConfig(100,50,3)
    return a,b,ConnectionHealthMonitor(a,config),ConnectionHealthMonitor(b,config)


class TestMacHealth(unittest.TestCase):
    def test_wire_format_validation(self):
        msg=HeartbeatMessage(HeartbeatKind.PROBE,bytes(range(16)),1)
        expected=bytes.fromhex("41484c5401010000000102030405060708090a0b0c0d0e0f0000000000000001")
        self.assertEqual(msg.encode(),expected)
        self.assertEqual(len(expected),HEARTBEAT_BODY_BYTES)
        packet=msg.to_packet(11,22)
        wire=MacPacketCodec().encode(packet)
        self.assertEqual(len(wire),HEARTBEAT_PDU_BYTES)
        self.assertEqual(HeartbeatMessage.from_packet(MacPacketCodec().decode(wire)),msg)
        for body in (expected[:-1],expected+b"x",b"XXXX"+expected[4:],
                     expected[:4]+b"\x02"+expected[5:],
                     expected[:5]+b"\xff"+expected[6:],
                     expected[:7]+b"\x01"+expected[8:],expected[:-8]+bytes(8)):
            with self.subTest(body=body),self.assertRaises(ValueError):
                HeartbeatMessage.decode(body)
        for packet in (replace(packet,packet_id=0),replace(packet,stream_id=5),
                       replace(packet,policy=DeliveryPolicy.RELIABLE)):
            with self.subTest(packet=packet),self.assertRaises(ValueError):
                HeartbeatMessage.from_packet(packet)
        for seq in (-1,0,True,2**64):
            with self.assertRaises(ValueError):
                replace(msg,sequence=seq)

    def test_requires_established_session_and_valid_config(self):
        a,b=endpoints()
        with self.assertRaises(ValueError):
            ConnectionHealthMonitor(a)
        establish(a,b)
        for interval,timeout,misses in ((0,0,3),(100,101,3),(100,0,3),
                                       (100,50,0),(100,50,257),(True,1,3)):
            with self.subTest(values=(interval,timeout,misses)),self.assertRaises(ValueError):
                HealthConfig(interval,timeout,misses)
        with self.assertRaises(ValueError):
            ConnectionHealthMonitor(a,config=123)

    def test_single_monitor_per_session_prevents_sequence_reuse(self):
        a,b,x,y=monitors()
        x.poll(10)
        with self.assertRaisesRegex(ValueError,"already has"):
            ConnectionHealthMonitor(a)
        with self.assertRaisesRegex(ValueError,"already has"):
            ConnectionHealthMonitor(b)
        a.reset(11)
        self.assertEqual(x.snapshot(12).state,HealthState.CLOSED)
        self.assertEqual(x.snapshot(12).probes_cancelled,1)
        self.assertEqual(x.snapshot(13).probes_cancelled,1)
        self.assertEqual(x.snapshot(13).completed_probes,0)
        b.reset(14)
        establish(a,b,20)
        new=ConnectionHealthMonitor(a)
        with self.assertRaisesRegex(ValueError,"backwards"):
            new.poll(23)
        self.assertIsNotNone(new.poll(24))

    def test_healthy_independent_probes_and_measurements(self):
        a,b,x,y=monitors()
        self.assertEqual(x.snapshot(10).state,HealthState.UNKNOWN)
        p=x.poll(10)
        self.assertEqual(x.snapshot(11).pending_sequence,1)
        r=y.on_packet(p,15)
        self.assertEqual(y.snapshot(15).state,HealthState.UNKNOWN)
        self.assertIsNone(x.on_packet(r,20))
        s=x.snapshot(20)
        self.assertEqual(s.state,HealthState.HEALTHY)
        self.assertEqual(s.last_rtt_ns,10)
        self.assertEqual(s.success_rate,1)
        self.assertEqual(s.replies_received,1)
        self.assertEqual(s.pending_sequence,None)
        q=y.poll(20)
        self.assertIsNone(y.on_packet(x.on_packet(q,23),26))
        self.assertEqual(y.snapshot(26).last_rtt_ns,6)
        self.assertEqual(y.snapshot(26).state,HealthState.HEALTHY)
        self.assertEqual(x.snapshot(27).peer_probes_received,1)
        self.assertIsNone(x.poll(109))
        p=x.poll(110)
        x.on_packet(y.on_packet(p,114),126)
        s=x.snapshot(130)
        self.assertEqual(s.last_rtt_ns,16)
        self.assertEqual(s.mean_rtt_ns,13)
        self.assertEqual(s.reply_age_ns,4)
        self.assertEqual(s.probes_sent,2)
        self.assertEqual(s.completed_probes,2)
        self.assertEqual(a.session,b.session)

    def test_degraded_lost_and_recovery(self):
        a,b,x,y=monitors()
        p=x.poll(10)
        x.on_packet(y.on_packet(p,15),20)
        for start,expected in ((110,HealthState.DEGRADED),(210,HealthState.DEGRADED),
                               (310,HealthState.LOST)):
            x.poll(start)
            self.assertIsNone(x.poll(start+49))
            self.assertEqual(x.snapshot(start+50).state,expected)
        s=x.snapshot(360)
        self.assertEqual(s.consecutive_misses,3)
        self.assertEqual(s.probes_timed_out,3)
        self.assertEqual(s.success_rate,.25)
        self.assertIsNotNone(a.session)
        p=x.poll(410)
        x.on_packet(y.on_packet(p,415),420)
        s=x.snapshot(420)
        self.assertEqual(s.state,HealthState.HEALTHY)
        self.assertEqual(s.consecutive_misses,0)
        self.assertEqual(s.probes_timed_out,3)
        self.assertEqual(s.success_rate,.4)

    def test_late_duplicate_stale_and_foreign_packets(self):
        a,b,x,y=monitors()
        p=x.poll(10)
        r=y.on_packet(p,15)
        m=HeartbeatMessage.from_packet(r)
        for bad in (replace(m,session_id=bytes(16)).to_packet(22,11),
                    m.to_packet(33,11),m.to_packet(22,33),
                    replace(m,sequence=2).to_packet(22,11),replace(r,packet_id=0)):
            self.assertIsNone(x.on_packet(bad,20))
        self.assertEqual(x.snapshot(20).pending_sequence,1)
        self.assertEqual(x.snapshot(20).ignored_packets,5)
        self.assertIsNone(y.on_packet(p,21))
        self.assertEqual(y.snapshot(21).peer_probes_received,1)
        self.assertIsNone(x.on_packet(r,60)) # exactly at expiry
        self.assertEqual(x.snapshot(60).state,HealthState.DEGRADED)
        self.assertEqual(x.snapshot(60).replies_received,0)
        p2=x.poll(110)
        self.assertIsNone(x.on_packet(r,120))
        reply=y.on_packet(p2,122)
        x.on_packet(reply,125)
        x.on_packet(reply,126)
        self.assertEqual(x.snapshot(126).replies_received,1)

    def test_one_way_loss_does_not_claim_round_trip_health(self):
        _,_,x,y=monitors(HealthConfig(100,50,1))
        p=x.poll(10)
        self.assertIsNotNone(y.on_packet(p,15)) # reply is lost
        self.assertEqual(y.snapshot(15).state,HealthState.UNKNOWN)
        self.assertEqual(x.snapshot(60).state,HealthState.LOST)
        self.assertEqual(y.snapshot(60).peer_probes_received,1)
        p2=y.poll(60)
        # Discard its request to simulate failure in the other direction.
        self.assertIsNotNone(p2)
        self.assertEqual(y.snapshot(110).state,HealthState.LOST)

    def test_slow_poll_counts_only_actual_generated_probes(self):
        _,_,x,_=monitors()
        x.poll(10)
        p=x.poll(100_000)
        self.assertEqual(HeartbeatMessage.from_packet(p).sequence,2)
        s=x.snapshot(100_000)
        self.assertEqual(s.probes_sent,2)
        self.assertEqual(s.probes_timed_out,1)
        self.assertEqual(s.pending_sequence,2)
        self.assertIsNone(x.poll(100_000))
        with self.assertRaisesRegex(ValueError,"backwards"):
            x.poll(99999)

    def test_close_on_local_reset_and_ignore_previous_session(self):
        a,b,x,y=monitors()
        p=x.poll(10)
        old_reply=y.on_packet(p,11)
        a.reset(14)
        self.assertIsNone(x.on_packet(old_reply,15))
        self.assertEqual(x.snapshot(15).state,HealthState.CLOSED)
        self.assertIsNone(x.poll(16))
        self.assertEqual(x.snapshot(16).replies_received,0)
        self.assertEqual(y.snapshot(16).state,HealthState.UNKNOWN)
        b.reset(17)
        establish(a,b,20)
        self.assertEqual(y.snapshot(24).state,HealthState.CLOSED)
        self.assertEqual(x.snapshot(24).state,HealthState.CLOSED)
        new=ConnectionHealthMonitor(a,HealthConfig(100,50,3))
        new.poll(25)
        self.assertIsNone(new.on_packet(old_reply,26))
        self.assertEqual(new.snapshot(26).ignored_packets,1)
        self.assertEqual(new.snapshot(26).state,HealthState.UNKNOWN)

    def test_bidirectional_actual_ofdm_heartbeat(self):
        a,b,x,y=monitors()
        ports={11:AddressedMacPort(11,a.limits),22:AddressedMacPort(22,b.limits)}

        def transport(p,i):
            tx=ports[p.source].encode(p,i,"QPSK","repetition")
            rx=WirelessChannel(sample_rate=4e6,snr_db=35,seed=900+i).apply(tx)
            batch=ports[p.destination].receive(rx,.001,i)
            self.assertEqual(len(batch.accepted),1)
            self.assertEqual(batch.accepted[0].packet,p)
            return batch.accepted[0].packet

        p=transport(x.poll(10),0)
        r=transport(y.on_packet(p,15),1)
        x.on_packet(r,20)
        p=transport(y.poll(20),2)
        r=transport(x.on_packet(p,25),3)
        y.on_packet(r,30)
        for monitor in (x,y):
            s=monitor.snapshot(30)
            self.assertEqual(s.state,HealthState.HEALTHY)
            self.assertEqual(s.last_rtt_ns,10)
            self.assertEqual(s.replies_received,1)
            self.assertEqual(s.peer_probes_received,1)


if __name__=="__main__":
    unittest.main()
