"""QoS profile for simultaneous multimedia and application data traffic.

The profile uses existing MAC stream classification and weighted scheduling;
it introduces no new wire fields or radio behavior. CONTROL packets are
classified as CONTROL by the MAC queue independently of their stream ID.
"""
from adaptive_sdr.mac.qos import QoSConfig, TrafficClass


MEDIA_STREAM_CLASSES = (
    (1, TrafficClass.VOICE),
    (2, TrafficClass.VIDEO),
    (4, TrafficClass.INTERACTIVE),
    (5, TrafficClass.BULK),
)


def multimedia_qos_config(*, weights=(12, 10, 8, 4, 1, 1),
                          control_reserved_packets=8,
                          control_reserved_bytes=8192,
                          realtime_reserved_packets=24,
                          realtime_reserved_bytes=24576,
                          voice_age_ns=100_000_000,
                          video_age_ns=250_000_000,
                          interactive_age_ns=500_000_000):
    """Return the recommended MAC QoS profile for the multimedia streams.

    Stream 1 is voice, stream 2 is video, stream 4 is interactive application
    data, and stream 5 is bulk/file data. MAC CONTROL frames remain in the
    independent control class regardless of stream ID.
    """
    return QoSConfig(
        stream_classes=MEDIA_STREAM_CLASSES,
        weights=tuple(weights),
        control_reserved_packets=control_reserved_packets,
        control_reserved_bytes=control_reserved_bytes,
        realtime_reserved_packets=realtime_reserved_packets,
        realtime_reserved_bytes=realtime_reserved_bytes,
        voice_age_ns=voice_age_ns,
        video_age_ns=video_age_ns,
        interactive_age_ns=interactive_age_ns,
    )
