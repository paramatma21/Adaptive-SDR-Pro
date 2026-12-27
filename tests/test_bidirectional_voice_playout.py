"""Native Opus voice, simulated bidirectional OFDM/MAC, jitter and PCM output."""
from dataclasses import replace
import unittest

from adaptive_sdr.mac.flow_control import CreditDisposition
from adaptive_sdr.multimedia.audio_jitter import AudioJitterBuffer,JitterConfig,JitterAdmission,PlayoutKind
from adaptive_sdr.multimedia.audio_playout import AudioPlayoutScheduler
from adaptive_sdr.multimedia.opus_codec import OpusEncoder,OpusDecoder,OpusUnavailable
from adaptive_sdr.multimedia.ptt import PttVoiceCodec
from adaptive_sdr.multimedia.voice_transport import VoiceTransmitter,VoiceReceiver
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from test_audio_io import Clock,Factory
from test_opus_codec import pcm
from test_voice_transport import setup,release,activate,finish

D=20_000_000


class TestBidirectionalVoicePlayout(unittest.TestCase):
    def test_bidirectional_native_voice_and_playout_with_packet_loss(self):
        try:
            encoder=OpusEncoder()
        except OpusUnavailable as exc:
            self.skipTest("native libopus unavailable: "+str(exc))
        with encoder,OpusEncoder() as encoder2,OpusDecoder() as decoder11,OpusDecoder() as decoder22:
            first_tx,rx11,eps,flows,arqs,ports,t=setup(sender=22)
            txs={22:first_tx,11:VoiceTransmitter(eps[11],flows[11])}
            rxs={11:rx11,22:VoiceReceiver(eps[22],txs[11].budget)}
            # Encoder-only use of PttVoiceCodec: decoder handles below are
            # used exclusively by the corresponding playout scheduler.
            codecs={22:PttVoiceCodec(eps[22],encoder,decoder22),
                    11:PttVoiceCodec(eps[11],encoder2,decoder11)}
            clock=Clock(t)
            factories={11:Factory(),22:Factory()}
            fixed=JitterConfig(min_delay_frames=3,initial_delay_frames=3,max_delay_frames=3)
            players={addr:AudioPlayoutScheduler(AudioJitterBuffer(rxs[addr],decoder,fixed),
                       clock=clock,stream_factory=factories[addr])
                     for addr,decoder in ((11,decoder11),(22,decoder22))}
            try:
                for player in players.values():
                    player.start(background=False)
                physeq=0
                for sender,receiver in ((22,11),(11,22)):
                    if sender==11:
                        with players[11].serialized(),players[22].serialized():
                            clock.ns=release(eps[22],eps[11],clock.ns+1)
                            clock.ns=activate(eps[11],eps[22],clock.ns+1)
                            report=flows[22].poll_credit(clock.ns)
                            self.assertIsNotNone(report)
                            self.assertEqual(flows[11].on_credit(report.packet,clock.ns),CreditDisposition.ACCEPTED)
                    tx=txs[sender]
                    due=None
                    for seq in range(3):
                        physeq+=1
                        if seq:
                            clock.step(D)
                        with players[11].serialized(),players[22].serialized():
                            raw=replace(pcm(eps[sender].audio,seq),
                                        stamp=eps[sender].audio.stamp(seq,clock.ns))
                            unit=codecs[sender].encode(raw,clock.ns)
                            self.assertTrue(tx.submit(unit,physeq,clock.ns).accepted)
                            lease=tx.prepare_next(physeq,clock.ns)
                            rr=lease.adaptive.burst.reservation
                            self.assertTrue(tx.eligible(lease.lease_id,rr.start_ns))
                            clock.ns=finish(tx,lease,True)
                        if seq==1:
                            continue  # Simulated over-air loss in each direction.
                        got=ports[receiver].receive(WirelessChannel(snr_db=35,seed=1101+physeq)
                            .apply(lease.adaptive.burst.iq),.001,rr.start_ns,clock.ns)
                        self.assertEqual(len(got.accepted),1)
                        msg=arqs[receiver].on_data(got.accepted[0].packet,clock.ns).data.received.message
                        accepted,admission=players[receiver].receive(msg.indication)
                        self.assertTrue(accepted.accepted)
                        self.assertEqual(admission,JitterAdmission.ACCEPTED)
                        if seq==0:
                            due=players[receiver].snapshot().jitter.next_due_ns
                    self.assertLessEqual(clock.ns,due)
                    for offset,kind in enumerate((PlayoutKind.DECODED,PlayoutKind.CONCEALED,PlayoutKind.DECODED)):
                        clock.ns=due+offset*D
                        out=players[receiver].service()
                        self.assertEqual((out.kind,out.frame.stamp.sequence),(kind,offset))
                        speaker=factories[receiver].stream
                        self.assertEqual(speaker.output(eps[receiver].audio.pcm_bytes),out.frame.pcm)
                        self.assertEqual(factories[sender].stream.output(eps[sender].audio.pcm_bytes),
                                         bytes(eps[sender].audio.pcm_bytes))
                    self.assertEqual(arqs[sender].snapshot(clock.ns).bitmap.window.arq.retransmissions_generated,0)
                    snap=players[receiver].snapshot()
                    self.assertEqual((snap.queued_decoded,snap.queued_concealed,snap.playback.delivered_frames),(2,1,3))
                with players[11].serialized(),players[22].serialized():
                    clock.ns=release(eps[11],eps[22],clock.ns+1)
                for addr in players:
                    self.assertIsNone(players[addr].service())
                    self.assertIsNone(players[addr].snapshot().receive_token)
            finally:
                for player in players.values():
                    player.close()


if __name__=="__main__":
    unittest.main()
