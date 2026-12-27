from adaptive_sdr.mac.flow_control import FlowDisposition
from adaptive_sdr.multimedia.architecture import (
    AudioConfig, EncodedFrame, MediaCodec, MediaKind, MediaRoute, VideoConfig,
)
from adaptive_sdr.multimedia.media_encoding import EncodedMediaBatch
from adaptive_sdr.multimedia.media_mac import MediaMacSubmissionCoordinator
from adaptive_sdr.multimedia.media_packetization import MediaSduPacketizer
from adaptive_sdr.multimedia.voice_transport import VoiceTxDisposition
from test_voice_transport import setup


def encoded_batch(now_ns, *, audio=True, video=True, video_payload=b"h264-access-unit"):
    audio_frames = ()
    video_frames = ()
    if audio:
        config = AudioConfig()
        audio_frames = (EncodedFrame(
            MediaKind.AUDIO, MediaCodec.OPUS, config,
            config.stamp(0, now_ns), b"opus-payload",
        ),)
    if video:
        config = VideoConfig(16, 16)
        video_frames = (EncodedFrame(
            MediaKind.VIDEO, MediaCodec.H264, config,
            config.stamp(0, now_ns), video_payload, True,
        ),)
    return EncodedMediaBatch(audio_frames, video_frames, now_ns)


def coordinator(*, bootstrap=True):
    tx, rx, endpoints, flows, arqs, ports, now = setup(sender=11, bootstrap=bootstrap)
    packetizer = MediaSduPacketizer(tx.controller, tx.budget, first_request_id=100)
    return MediaMacSubmissionCoordinator(packetizer, tx.flow, tx), tx, flows, now


def test_audio_uses_ptt_voice_transmitter_and_video_uses_shared_flow():
    owner, tx, flows, now = coordinator()
    result = owner.submit(encoded_batch(now), now)

    assert len(result.requests) == result.packetized.request_count
    audio = next(item for item in result.requests if item.route is MediaRoute.AUDIO)
    video = [item for item in result.requests if item.route is MediaRoute.VIDEO]
    assert audio.accepted
    assert audio.disposition is VoiceTxDisposition.ACCEPTED
    assert len(audio.packet_ids) == 1
    assert len(video) == len(result.packetized.video)
    assert all(item.accepted for item in video)
    assert all(item.disposition is FlowDisposition.ACCEPTED for item in video)
    assert tx.snapshot().tracked_packets == 1
    assert tx.queue.snapshot(now).queued_packets == len(audio.packet_ids) + sum(
        len(item.packet_ids) for item in video
    )


def test_inactive_ptt_suppresses_audio_without_blocking_video():
    owner, tx, flows, now = coordinator()
    tx.controller.release(now + 1)
    batch = encoded_batch(now + 1)
    result = owner.submit(batch, now + 1)

    assert result.packetized.audio is None
    assert result.packetized.audio_unit is None
    assert not result.packetized.audio_admitted
    assert len(result.requests) == len(result.packetized.video)
    assert all(item.route is MediaRoute.VIDEO and item.accepted for item in result.requests)


def test_no_fresh_credit_is_reported_per_track_without_false_admission():
    owner, tx, flows, now = coordinator(bootstrap=False)
    result = owner.submit(encoded_batch(now), now)

    assert result.rejected_count == len(result.requests)
    assert all(not item.accepted for item in result.requests)
    audio = next(item for item in result.requests if item.route is MediaRoute.AUDIO)
    video = [item for item in result.requests if item.route is MediaRoute.VIDEO]
    assert audio.disposition is VoiceTxDisposition.FLOW_REJECTED
    assert audio.flow_disposition is FlowDisposition.NO_CREDIT
    assert all(item.disposition is FlowDisposition.NO_CREDIT for item in video)
    assert all(item.flow_disposition is FlowDisposition.NO_CREDIT for item in result.requests)
    assert tx.snapshot().tracked_packets == 0


def test_coordinator_rejects_mismatched_flow_or_ptt_ownership():
    from adaptive_sdr.multimedia.media_mac import MediaMacSubmissionCoordinator
    from adaptive_sdr.multimedia.media_packetization import MediaSduPacketizer
    from adaptive_sdr.multimedia.voice_transport import VoiceTransmitter
    from adaptive_sdr.multimedia.architecture import MediaMacBudget
    from adaptive_sdr.multimedia.ptt import PttController
    from adaptive_sdr.mac.connection import ConnectionSession

    tx, rx, endpoints, flows, arqs, ports, now = setup(sender=11)
    other_controller = PttController(
        ConnectionSession(11, 22, 101, 202, 512, 512), 11, now,
    )
    other_packetizer = MediaSduPacketizer(other_controller, tx.budget)
    try:
        MediaMacSubmissionCoordinator(other_packetizer, tx.flow, tx)
    except ValueError as exc:
        assert "same PTT controller" in str(exc)
    else:
        raise AssertionError("mismatched PTT controller was accepted")

    other_flow = flows[22]
    try:
        MediaMacSubmissionCoordinator(
            MediaSduPacketizer(tx.controller, tx.budget),
            other_flow,
            tx,
        )
    except ValueError as exc:
        assert "same flow controller" in str(exc)
    else:
        raise AssertionError("mismatched flow controller was accepted")


def test_timed_dispatcher_transmits_voice_only_after_final_ptt_check():
    from adaptive_sdr.mac.architecture import PhyTxResult
    from adaptive_sdr.multimedia.media_mac import MediaMacTxDispatcher
    from test_voice_transport import unit

    tx, rx, endpoints, flows, arqs, ports, now = setup(sender=11)
    audio = unit(tx.controller, 0, now, now)
    assert tx.submit(audio, 900, now).accepted

    dispatcher = MediaMacTxDispatcher(tx)
    lease = dispatcher.prepare(1, now)
    assert lease is not None
    start = lease.adaptive.burst.reservation.start_ns
    end = lease.adaptive.burst.reservation.end_ns
    calls = []

    outcome = dispatcher.execute(
        lease, start,
        lambda prepared: (
            calls.append(prepared.lease_id)
            or PhyTxResult(prepared.adaptive.burst.phy_sequence, True, end)
        ),
    )

    assert calls == [lease.lease_id]
    assert outcome.transmitted and outcome.eligible
    assert outcome.completed_ns == end
    assert tx.queue.snapshot(end).active is None
    assert tx.snapshot().transmitted_packets == 1


def test_timed_dispatcher_rechecks_ptt_at_reserved_start():
    from adaptive_sdr.multimedia.media_mac import MediaMacTxDispatcher
    from test_voice_transport import unit

    tx, rx, endpoints, flows, arqs, ports, now = setup(sender=11)
    audio = unit(tx.controller, 0, now, now)
    assert tx.submit(audio, 901, now).accepted

    dispatcher = MediaMacTxDispatcher(tx)
    lease = dispatcher.prepare(2, now)
    start = lease.adaptive.burst.reservation.start_ns
    tx.controller.release(start - 1)
    calls = []

    outcome = dispatcher.execute(lease, start, lambda prepared: calls.append(prepared))

    assert not outcome.transmitted
    assert not outcome.eligible
    assert "eligibility" in outcome.reason
    assert calls == []
    assert tx.queue.snapshot(start).active is None
    assert dispatcher.snapshot()["ineligible"] == 1


def test_timed_dispatcher_handles_phy_failure_and_exception():
    from adaptive_sdr.mac.architecture import PhyTxResult, ServiceRequest, DeliveryPolicy
    from adaptive_sdr.multimedia.media_mac import MediaMacTxDispatcher

    tx, rx, endpoints, flows, arqs, ports, now = setup(sender=11)
    assert flows[11].submit(
        ServiceRequest(950, 2, b"video-sdu", DeliveryPolicy.BEST_EFFORT, now),
        now,
    ).accepted

    dispatcher = MediaMacTxDispatcher(tx)
    lease = dispatcher.prepare(3, now)
    start = lease.adaptive.burst.reservation.start_ns
    failed = dispatcher.execute(
        lease, start,
        lambda prepared: PhyTxResult(
            prepared.adaptive.burst.phy_sequence, False, start, "device underrun",
        ),
    )
    assert failed.eligible and not failed.transmitted
    assert "underrun" in failed.reason
    assert tx.queue.snapshot(start).active is None

    assert flows[11].submit(
        ServiceRequest(951, 2, b"next-video-sdu", DeliveryPolicy.BEST_EFFORT, start),
        start,
    ).accepted
    lease = dispatcher.prepare(4, start)
    next_start = lease.adaptive.burst.reservation.start_ns
    raised = dispatcher.execute(
        lease, next_start,
        lambda prepared: (_ for _ in ()).throw(RuntimeError("USB transport error")),
    )
    assert raised.eligible and not raised.transmitted
    assert "USB transport error" in raised.reason
    assert tx.queue.snapshot(next_start).active is None
    assert dispatcher.snapshot()["transport_failures"] == 1


def test_timed_dispatcher_requires_exact_tdd_start_without_consuming_lease():
    from adaptive_sdr.multimedia.media_mac import MediaMacTxDispatcher
    from test_voice_transport import unit

    tx, rx, endpoints, flows, arqs, ports, now = setup(sender=11)
    audio = unit(tx.controller, 0, now, now)
    assert tx.submit(audio, 902, now).accepted

    dispatcher = MediaMacTxDispatcher(tx)
    lease = dispatcher.prepare(5, now)
    start = lease.adaptive.burst.reservation.start_ns

    try:
        dispatcher.execute(lease, start + 1, lambda prepared: None)
    except ValueError as exc:
        assert "exact reserved TDD start" in str(exc)
    else:
        raise AssertionError("off-slot execution was accepted")

    assert tx.queue.snapshot(start).active is not None
