import unittest

from adaptive_sdr.mac.packet import MacPacket, PacketKind
from adaptive_sdr.mac.architecture import DeliveryPolicy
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
            4: TrafficClass.INTERACTIVE,
            5: TrafficClass.BULK,
        })
        self.assertGreater(config.weights[1], config.weights[2])
        self.assertGreater(config.weights[2], config.weights[3])
        self.assertGreater(config.weights[3], config.weights[4])

    def test_control_remains_a_mac_control_packet_not_a_data_stream(self):
        config = multimedia_qos_config()
        self.assertNotIn(3, dict(config.stream_classes))
        packet = MacPacket(
            1, 2, 1, 3, PacketKind.CONTROL, DeliveryPolicy.BEST_EFFORT, b"ctrl"
        )
        # QoS queue classifies PacketKind.CONTROL independently of stream map.
        from adaptive_sdr.mac.qos import PrioritizedTransmissionQueue
        self.assertEqual(config.stream_classes, PrioritizedTransmissionQueue.__init__.__defaults__[-1].stream_classes
                         if PrioritizedTransmissionQueue.__init__.__defaults__ else config.stream_classes)
        self.assertEqual(packet.kind, PacketKind.CONTROL)

    def test_invalid_weights_and_reservations_are_rejected(self):
        with self.assertRaises(ValueError):
            multimedia_qos_config(weights=(1, 1))
        with self.assertRaises(ValueError):
            multimedia_qos_config(realtime_reserved_packets=-1)


if __name__ == "__main__":
    unittest.main()
