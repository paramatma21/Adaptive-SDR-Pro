"""Phase 9.14: select native modulation/FEC per MAC PDU before TDD reservation.

Feedback uses Phase 9.13's compact schema. No padded Phase 8 feature vectors,
peer clock guesses, ARQ changes, payload modification or RF operation.
"""
from dataclasses import dataclass
import math

from adaptive_sdr.intelligence.compact_acm import CompactModel, ROBUST, profile_samples
from adaptive_sdr.mac.architecture import UINT32_MAX, _uint
from adaptive_sdr.mac.channel_feedback import ChannelFeedbackEndpoint
from adaptive_sdr.mac.connection import ConnectionRole
from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.tdd import TddScheduledPort, ScheduledBurst, sample_airtime_ns


@dataclass(frozen=True,slots=True)
class AdaptiveProfileConfig:
    target_success: float = .9
    min_groups: int = 3
    switch_gain: float = .05

    def __post_init__(self):
        if (isinstance(self.target_success,bool) or not math.isfinite(self.target_success)
                or not 0<self.target_success<=1 or type(self.min_groups) is not int or self.min_groups<1
                or isinstance(self.switch_gain,bool) or not math.isfinite(self.switch_gain)
                or not 0<=self.switch_gain<1):
            raise ValueError('invalid compact ACM policy')


@dataclass(frozen=True,slots=True)
class ProfileDecision:
    modulation: str
    coding: str
    reason: str
    report_sequence: int | None
    feedback_age_at_finish_ns: int | None
    predicted_success: float | None
    training_group_support: int | None
    sample_count: int
    expected_goodput_bps: float | None

    @property
    def profile(self):
        return self.modulation,self.coding


@dataclass(frozen=True,slots=True)
class AdaptiveBurst:
    burst: ScheduledBurst
    decision: ProfileDecision


@dataclass(frozen=True,slots=True)
class AdaptiveProfileSnapshot:
    prepared: int
    model_prepared: int
    robust_prepared: int
    control_prepared: int
    switches: int
    last_data_profile: tuple | None


class AdaptiveProfileTransmitter:
    """One controller per bound feedback manager and TDD port.

    Use prepare for DATA and CONTROL. A retransmission can explicitly request
    robust mode; MAC identities and ARQ state stay unchanged. Profile choices
    never alter existing reservations or provisioned sample rate. The PHY's
    existing fixed bootstrap header signals each selected native profile.
    """
    def __init__(self,feedback,port,model,config=None):
        if not isinstance(feedback,ChannelFeedbackEndpoint) or not isinstance(port,TddScheduledPort):
            raise ValueError('expected compact feedback and TDD port')
        feedback._check_port(port) # same MAC package; enforce existing peer/role binding
        if not isinstance(model,CompactModel):
            raise ValueError('expected trained compact ACM model')
        if config is not None and not isinstance(config,AdaptiveProfileConfig):
            raise ValueError('expected adaptive profile config')
        self.feedback,self.port,self.model=feedback,port,model
        self.config=config if config is not None else AdaptiveProfileConfig()
        self._last_data=None
        self._prepared=self._model=self._robust=self._control=self._switches=0

    def _check_packet(self,packet):
        if (not isinstance(packet,MacPacket) or packet.source!=self.port.local_address
                or packet.destination!=self.port.peer_address
                or packet.wire_size>self.feedback._session.agreed_pdu_bytes):
            raise ValueError('packet outside bound connection or negotiated MTU')

    def _forecast(self,samples,earliest):
        """Predict existing scheduler's next reservation end without reserving."""
        duration=sample_airtime_ns(samples,self.port.sample_rate_hz)
        scheduler=self.port.scheduler
        plan,role=scheduler.plan,scheduler.role
        c=plan.config
        limit=c.initiator_slot_ns if role==ConnectionRole.INITIATOR else c.responder_slot_ns
        if duration>limit:
            return None
        slot=plan.next_tx_slot(role,earliest)
        start=max(earliest,slot.start_ns)
        if start+duration>slot.end_ns:
            slot=plan.next_tx_slot(role,slot.end_ns)
            start=slot.start_ns
        return start+duration

    def prepare(self,packet,phy_sequence,now_ns,*,retry=False):
        self._check_packet(packet)
        _uint(phy_sequence,UINT32_MAX,'adaptive PHY sequence')
        if type(retry) is not bool:
            raise ValueError('retry must be boolean')
        state=self.feedback.snapshot(now_ns)
        if not state.active:
            raise ValueError('adaptive MAC session closed')
        earliest=self.port.scheduler.snapshot(now_ns).next_available_ns
        received=state.latest
        chosen=None
        reason='control' if packet.kind==PacketKind.CONTROL else 'retry_robust' if retry else 'no_fresh_feedback'
        if packet.kind==PacketKind.DATA and not retry and received is not None:
            reason='no_supported_model_candidate'
            candidates=[]
            for p,prob,support in self.model.scores(received.report.quality,packet.wire_size,self.port.sample_rate_hz):
                if prob<self.config.target_success or support<self.config.min_groups:
                    continue
                n=profile_samples(p,packet.wire_size)
                end=self._forecast(n,earliest)
                if end is None or end-received.report.measured_ns>self.feedback.config.max_age_ns:
                    continue
                rate=packet.wire_size*8*self.port.sample_rate_hz/n*prob
                candidates.append((p,prob,support,n,end,rate))
            if candidates:
                chosen=max(candidates,key=lambda v:(v[5],v[1],-v[3]))
                reason='model_selected'
                # Avoid tiny predicted goodput upgrades; never retain a profile
                # that failed reliability, model-domain or freshness checks.
                previous=next((v for v in candidates if v[0]==self._last_data),None)
                if previous is not None and chosen[0]!=previous[0] and chosen[5]<=previous[5]*(1+self.config.switch_gain):
                    chosen=previous; reason='model_hold'
        if chosen is None:
            p=ROBUST; prob=support=rate=None
            n=profile_samples(p,packet.wire_size)
            end=self._forecast(n,earliest)
            if end is None:
                raise ValueError('robust fallback cannot fit TDD slot; fragment or configure a longer slot')
            report_sequence=age=None
        else:
            p,prob,support,n,end,rate=chosen
            report_sequence=received.report.sequence
            age=end-received.report.measured_ns
        burst=self.port.prepare(packet,phy_sequence,*p,now_ns)
        if burst.iq.size!=n or burst.reservation.end_ns!=end:
            raise RuntimeError('adaptive frame prediction differs from actual TDD reservation')
        decision=ProfileDecision(*p,reason,report_sequence,age,prob,support,n,rate)
        self._prepared+=1
        if packet.kind==PacketKind.CONTROL:
            self._control+=1
        else:
            if self._last_data is not None and self._last_data!=p:
                self._switches+=1
            self._last_data=p
            if chosen is None: self._robust+=1
            else: self._model+=1
        return AdaptiveBurst(burst,decision)

    def snapshot(self):
        return AdaptiveProfileSnapshot(self._prepared,self._model,self._robust,self._control,self._switches,self._last_data)
