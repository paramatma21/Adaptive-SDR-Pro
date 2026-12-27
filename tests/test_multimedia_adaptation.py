from types import SimpleNamespace

import pytest

from adaptive_sdr.multimedia.adaptation import (
    MultimediaAdaptationController,
    MultimediaAdaptationConfig,
)
from adaptive_sdr.multimedia.architecture import AudioConfig, VideoConfig


def plan(sequence, goodput=3_000_000, confidence=0.9, age=0.01):
    return SimpleNamespace(
        reason="selected",
        profile=object(),
        feedback_sequence=sequence,
        feedback_age_s=age,
        expected_goodput_bps=goodput,
        probability=confidence,
    )


def test_ai_goodput_selects_bitrate_resolution_and_frame_rate_after_hysteresis():
    controller = MultimediaAdaptationController()
    first = controller.update(plan(1), now_s=10.0)
    second = controller.update(plan(2), now_s=10.1)
    assert not first.upgraded and not second.upgraded
    third = controller.update(plan(3), now_s=10.2)
    assert third.upgraded
    assert third.audio.bitrate_bps == 32_000
    assert third.video == VideoConfig(1280, 720, 30, 1, 1_500_000)


def test_bad_channel_and_queue_conditions_downgrade_immediately():
    controller = MultimediaAdaptationController(
        audio_config=AudioConfig(bitrate_bps=32_000),
        video_config=VideoConfig(1280, 720, 30, 1, 1_500_000),
    )
    result = controller.update(
        plan(1, goodput=150_000),
        now_s=10.0,
        loss_rate=0.25,
        queue_delay_ns=200_000_000,
        jitter_ns=60_000_000,
    )
    assert result.downgraded
    assert result.audio.bitrate_bps == 12_000
    assert result.video.bitrate_bps == 60_000


@pytest.mark.parametrize("bad", [
    SimpleNamespace(reason="missing_feedback", profile=None),
    SimpleNamespace(reason="selected", profile=object(), feedback_sequence=1,
                    feedback_age_s=1.0, expected_goodput_bps=1e6, probability=0.9),
    SimpleNamespace(reason="selected", profile=object(), feedback_sequence=1,
                    feedback_age_s=0.01, expected_goodput_bps=1e6, probability=0.1),
])
def test_rejects_missing_stale_or_low_confidence_ai_plan(bad):
    controller = MultimediaAdaptationController()
    with pytest.raises(ValueError):
        controller.update(bad, now_s=10.0)


def test_rejects_replayed_feedback_sequence():
    controller = MultimediaAdaptationController()
    controller.update(plan(5), now_s=10.0)
    with pytest.raises(ValueError, match="out-of-order"):
        controller.update(plan(5), now_s=10.1)


def test_loss_jitter_and_queue_delay_never_create_negative_budget():
    controller = MultimediaAdaptationController()
    result = controller.update(
        plan(1, goodput=1),
        now_s=10.0,
        loss_rate=1.0,
        queue_delay_ns=10**12,
        jitter_ns=10**12,
    )
    assert result.usable_budget_bps == 0
    assert result.video_budget_bps == 0


def test_config_rejects_unsorted_or_duplicate_ladders():
    with pytest.raises(ValueError):
        MultimediaAdaptationConfig(audio_bitrates_bps=(24_000, 12_000))
    with pytest.raises(ValueError):
        MultimediaAdaptationConfig(video_profiles=(
            VideoConfig(320, 240, 10, 1, 120_000),
            VideoConfig(160, 120, 5, 1, 60_000),
        ))
