from adaptive_sdr.mac.architecture import PhyTxResult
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


def test_unified_lease_lifecycle_prepares_and_completes_video_packets():
    owner, tx, flows, now = coordinator()
    result = owner.submit(encoded_batch(now, audio=False), now)
    video_ids = {
        packet_id
        for item in result.requests
        for packet_id in item.packet_ids
    }
    assert video_ids

    lease = owner.prepare_next(1, now)
    assert lease is not None
    assert lease.record.packet.stream_id == MediaRoute.VIDEO.stream_id
    assert lease.record.packet.packet_id in video_ids

    burst = lease.adaptive.burst
    reservation = burst.reservation
    assert owner.eligible(lease.lease_id, reservation.start_ns)
    owner.complete(
        lease.lease_id,
        PhyTxResult(burst.phy_sequence, True, reservation.end_ns),
    )
    snapshot = tx.queue.snapshot(reservation.end_ns)
    assert snapshot.active is None
    assert snapshot.transport_successes == 1


def test_unified_lease_lifecycle_keeps_voice_ptt_gate():
    owner, tx, flows, now = coordinator()
    result = owner.submit(encoded_batch(now, video=False), now)
    audio = next(item for item in result.requests if item.route is MediaRoute.AUDIO)
    assert audio.accepted

    lease = owner.prepare_next(1, now)
    assert lease is not None
    assert lease.record.packet.stream_id == MediaRoute.AUDIO.stream_id

    burst = lease.adaptive.burst
    reservation = burst.reservation
    assert owner.eligible(lease.lease_id, reservation.start_ns)
    owner.complete(
        lease.lease_id,
        PhyTxResult(burst.phy_sequence, True, reservation.end_ns),
    )
    assert tx.snapshot().transmitted_packets == 1
    assert tx.snapshot().tracked_packets == 0


def test_adaptation_boundary_reports_nonempty_then_drained_mac_queue():
    owner, tx, flows, now = coordinator()
    assert owner.is_idle(now)
    result = owner.submit(encoded_batch(now, audio=False), now)
    assert result.accepted_count > 0
    assert not owner.is_idle(now)
