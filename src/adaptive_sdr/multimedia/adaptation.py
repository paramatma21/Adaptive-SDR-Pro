"""AI-guided multimedia bitrate and video operating-point selection."""
from dataclasses import dataclass
import math

from adaptive_sdr.multimedia.architecture import AudioConfig, VideoConfig


@dataclass(frozen=True, slots=True)
class MultimediaAdaptationConfig:
    video_profiles: tuple = (
        VideoConfig(160, 120, 5, 1, 60_000),
        VideoConfig(320, 240, 10, 1, 120_000),
        VideoConfig(640, 360, 15, 1, 300_000),
        VideoConfig(640, 480, 20, 1, 500_000),
        VideoConfig(1280, 720, 30, 1, 1_500_000),
    )
    audio_bitrates_bps: tuple = (12_000, 16_000, 24_000, 32_000)
    goodput_safety_fraction: float = 0.72
    control_reserve_bps: int = 8_000
    target_queue_delay_ns: int = 100_000_000
    target_jitter_ns: int = 30_000_000
    upgrade_observations: int = 3
    minimum_confidence: float = 0.50
    maximum_feedback_age_s: float = 0.5

    def __post_init__(self):
        if not isinstance(self.video_profiles, tuple) or not self.video_profiles:
            raise ValueError("video profiles must be a nonempty tuple")
        if any(not isinstance(p, VideoConfig) for p in self.video_profiles):
            raise ValueError("invalid video profile")
        rates = tuple(p.bitrate_bps for p in self.video_profiles)
        if rates != tuple(sorted(set(rates))):
            raise ValueError("video profiles must have unique increasing bitrates")
        if (not isinstance(self.audio_bitrates_bps, tuple)
                or not self.audio_bitrates_bps
                or any(type(v) is not int or not 6_000 <= v <= 256_000
                       for v in self.audio_bitrates_bps)
                or self.audio_bitrates_bps != tuple(sorted(set(self.audio_bitrates_bps)))):
            raise ValueError("invalid audio bitrate ladder")
        if not math.isfinite(self.goodput_safety_fraction) or not 0.1 <= self.goodput_safety_fraction <= 0.95:
            raise ValueError("invalid goodput safety fraction")
        for value in (self.control_reserve_bps, self.target_queue_delay_ns,
                      self.target_jitter_ns, self.upgrade_observations):
            if type(value) is not int or value < 1:
                raise ValueError("invalid adaptation limit")
        if not math.isfinite(self.minimum_confidence) or not 0 <= self.minimum_confidence <= 1:
            raise ValueError("invalid confidence threshold")
        if not math.isfinite(self.maximum_feedback_age_s) or self.maximum_feedback_age_s <= 0:
            raise ValueError("invalid feedback age")


@dataclass(frozen=True, slots=True)
class MultimediaAdaptationDecision:
    audio: AudioConfig
    video: VideoConfig
    estimated_goodput_bps: float
    usable_budget_bps: int
    video_budget_bps: int
    feedback_sequence: int
    confidence: float
    downgraded: bool
    upgraded: bool


class MultimediaAdaptationController:
    """Convert a fresh AI ACM plan and live impairments into media settings.

    Downgrades are immediate; upgrades require consecutive observations.
    The decision is applied at a media-session/codec boundary, not by
    mutating a running native codec.
    """

    def __init__(self, audio_config=None, video_config=None, config=None):
        self.config = config or MultimediaAdaptationConfig()
        if not isinstance(self.config, MultimediaAdaptationConfig):
            raise ValueError("expected MultimediaAdaptationConfig")
        self.audio_base = audio_config or AudioConfig()
        if not isinstance(self.audio_base, AudioConfig):
            raise ValueError("expected AudioConfig")
        base_video = video_config or self.config.video_profiles[0]
        if not isinstance(base_video, VideoConfig):
            raise ValueError("expected VideoConfig")
        self.audio_index = min(range(len(self.config.audio_bitrates_bps)),
                               key=lambda i: abs(self.config.audio_bitrates_bps[i] - self.audio_base.bitrate_bps))
        self.video_index = min(range(len(self.config.video_profiles)),
                               key=lambda i: abs(self.config.video_profiles[i].bitrate_bps - base_video.bitrate_bps))
        self.last_sequence = -1
        self.upgrade_candidate = None
        self.upgrade_count = 0

    def update(self, plan, *, now_s, loss_rate=0.0, queue_delay_ns=0, jitter_ns=0):
        if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(now_s) or now_s < 0:
            raise ValueError("invalid current time")
        if isinstance(loss_rate, bool) or not isinstance(loss_rate, (int, float)) or not math.isfinite(loss_rate) or not 0 <= loss_rate <= 1:
            raise ValueError("invalid packet loss rate")
        for value in (queue_delay_ns, jitter_ns):
            if type(value) is not int or value < 0:
                raise ValueError("invalid queue delay or jitter")
        if getattr(plan, "reason", None) != "selected" or getattr(plan, "profile", None) is None:
            raise ValueError("fresh AI ACM plan required")
        seq, age = getattr(plan, "feedback_sequence", None), getattr(plan, "feedback_age_s", None)
        goodput, confidence = getattr(plan, "expected_goodput_bps", None), getattr(plan, "probability", None)
        if type(seq) is not int or seq <= self.last_sequence:
            raise ValueError("duplicate or out-of-order feedback")
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age) or not 0 <= age <= self.config.maximum_feedback_age_s:
            raise ValueError("stale AI feedback")
        if isinstance(goodput, bool) or not isinstance(goodput, (int, float)) or not math.isfinite(goodput) or goodput <= 0:
            raise ValueError("invalid expected goodput")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or confidence < self.config.minimum_confidence or confidence > 1:
            raise ValueError("AI confidence below threshold")

        q = 1.0 / (1.0 + queue_delay_ns / self.config.target_queue_delay_ns)
        j = 1.0 / (1.0 + jitter_ns / self.config.target_jitter_ns)
        usable = max(0, int(goodput * self.config.goodput_safety_fraction * q * j * (1.0 - loss_rate)) - self.config.control_reserve_bps)
        audio_ladder = self.config.audio_bitrates_bps
        wanted_audio = max((i for i, rate in enumerate(audio_ladder) if rate <= usable // 5), default=0)
        video_budget = max(0, usable - audio_ladder[wanted_audio])
        wanted_video = max((i for i, p in enumerate(self.config.video_profiles) if p.bitrate_bps <= video_budget), default=0)

        old_audio, old_video = self.audio_index, self.video_index
        downgrade = wanted_audio < old_audio or wanted_video < old_video
        upgrade = False
        if downgrade:
            self.audio_index = min(old_audio, wanted_audio)
            self.video_index = min(old_video, wanted_video)
            self.upgrade_candidate, self.upgrade_count = None, 0
        elif wanted_audio > old_audio or wanted_video > old_video:
            candidate = (wanted_audio, wanted_video)
            if candidate == self.upgrade_candidate:
                self.upgrade_count += 1
            else:
                self.upgrade_candidate, self.upgrade_count = candidate, 1
            if self.upgrade_count >= self.config.upgrade_observations:
                self.audio_index, self.video_index = candidate
                self.upgrade_candidate, self.upgrade_count = None, 0
                upgrade = True
        else:
            self.upgrade_candidate, self.upgrade_count = None, 0

        self.last_sequence = seq
        audio = AudioConfig(self.audio_base.sample_rate_hz, self.audio_base.channels,
                            self.audio_base.frame_ms, audio_ladder[self.audio_index])
        selected = self.config.video_profiles[self.video_index]
        video = VideoConfig(selected.width, selected.height, selected.fps_num,
                            selected.fps_den, selected.bitrate_bps)
        return MultimediaAdaptationDecision(audio, video, float(goodput), usable,
                                             video_budget, seq, float(confidence),
                                             downgrade, upgrade)
