import unittest

from adaptive_sdr.mac.qos import TrafficClass
from adaptive_sdr.multimedia.qos import (
    MEDIA_STREAM_CLASSES,
    multimedia_qos_config,
)


class TestMultimediaQoSProfile(unittest.TestCase):
    def test_profile_prioritizes_voice_video_interactive_and_bulk(self):
        config = multimedia_qos_config()
        self.assertEqual(config.stream_classes, MEDIA_STREAM_CLASSES)
        self.assertEqual(dict(config.stream_classes), {
            1: TrafficClass.VOICE,
            2: TrafficClass.VIDEO,
            3: TrafficClass.INTERACTIVE,
            4: TrafficClass.BULK,
        })
        self.assertGreater(config.weights[1], config.weights[2])
        self.assertGreater(config.weights[2], config.weights[3])
        self.assertGreater(config.weights[3], config.weights[4])

    def test_control_stream_is_not_misclassified_as_application_data(self):
        config = multimedia_qos_config()
        # MAC CONTROL packets are independently classified by packet kind;
        # stream 3 remains available for interactive DATA traffic.
        self.assertEqual(dict(config.stream_classes)[3], TrafficClass.INTERACTIVE)

    def test_invalid_weights_and_reservations_are_rejected(self):
        with self.assertRaises(ValueError):
            multimedia_qos_config(weights=(1, 1))
        with self.assertRaises(ValueError):
            multimedia_qos_config(realtime_reserved_packets=-1)


if __name__ == "__main__":
    unittest.main()
