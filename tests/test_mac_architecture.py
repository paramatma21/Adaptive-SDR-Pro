from dataclasses import FrozenInstanceError
import unittest

import numpy as np

from adaptive_sdr.mac import (
    DeliveryPolicy, MacLimits, PhyRxIndication, PhyTxRequest, PhyTxResult, ServiceIndication,
    ServiceRequest, ServiceStatus, SubmissionState)
from adaptive_sdr.mac.phy_adapter import ReferencePhyPort
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.phy.advanced_frame import FrameHeader
from adaptive_sdr.phy.bit_pipeline import BitPipeline


class TestMacArchitecture(unittest.TestCase):
    def test_application_contracts_and_limits(self):
        request = ServiceRequest(42, 3, b"hello", DeliveryPolicy.RELIABLE, 100)
        limits = MacLimits(max_sdu_bytes=10, max_pdu_bytes=4)
        limits.check_request(request)
        with self.assertRaisesRegex(ValueError, "PDU limit"):
            limits.check_pdu(request.payload)
        with self.assertRaisesRegex(ValueError, "SDU limit"):
            limits.check_request(ServiceRequest(43, 3, bytes(11), DeliveryPolicy.BEST_EFFORT, 100))
        self.assertEqual(ServiceIndication(3, b"hello", 200).payload, request.payload)
        self.assertEqual(ServiceStatus(42, SubmissionState.ACCEPTED, 101).state, SubmissionState.ACCEPTED)
        self.assertEqual(ServiceStatus(42, SubmissionState.FAILED, 300, "timeout").reason, "timeout")
        with self.assertRaises(ValueError):
            ServiceStatus(42, SubmissionState.FAILED, 300)
        with self.assertRaises(FrozenInstanceError):
            request.payload = b"modified"

    def test_invalid_contracts(self):
        for args in ((-1, 1, b"ok", DeliveryPolicy.RELIABLE, 0),
                     (1, 2**32, b"ok", DeliveryPolicy.RELIABLE, 0),
                     (1, 1, bytearray(b"x"), DeliveryPolicy.RELIABLE, 0),
                     (1, 1, b"", DeliveryPolicy.RELIABLE, 0),
                     (1, 1, b"x", "reliable", 0),
                     (1, 1, b"x", DeliveryPolicy.RELIABLE, -1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ServiceRequest(*args)
        for args in ((0, 100), (100, 0), (100, 1048577), (True, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                MacLimits(*args)

    def test_phy_request_validation(self):
        for args in ((b"", 0, "QPSK", "none", 4e6),
                     (b"x", -1, "QPSK", "none", 4e6),
                     (b"x", 2**32, "QPSK", "none", 4e6),
                     (b"x", 0, "unknown", "none", 4e6),
                     (b"x", 0, "QPSK", "unknown", 4e6),
                     (b"x", 0, "QPSK", "none", float("nan"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                PhyTxRequest(*args)
        h = FrameHeader("QPSK", "none", 0, 2, 8, 8)
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            PhyRxIndication(h, b"x", 0, 0, 0.)
        with self.assertRaises(ValueError):
            PhyRxIndication(h, b"xy", -1, 0, 0.)

    def test_transport_result_is_not_peer_delivery(self):
        result = PhyTxResult(17, True, 200)
        self.assertTrue(result.transmitted)
        self.assertFalse(hasattr(result, "delivered"))
        self.assertEqual(PhyTxResult(17, False, 201, "transport error").reason, "transport error")
        with self.assertRaises(ValueError):
            PhyTxResult(17, False, 201)
        with self.assertRaises(ValueError):
            PhyTxResult(17, 1, 201)

    def test_actual_two_direction_phy_boundary(self):
        a, b = ReferencePhyPort(), ReferencePhyPort()
        directions = [(a, b, b"A to B: application PDU", 17, "QPSK", "repetition"),
                      (b, a, b"B to A: return PDU", 38, "16QAM", "convolutional")]
        for i, (tx, rx, payload, sequence, modulation, coding) in enumerate(directions):
            with self.subTest(direction=i):
                request = PhyTxRequest(payload, sequence, modulation, coding, 4e6)
                wave = tx.encode(request)
                self.assertEqual(wave.ndim, 1)
                self.assertGreater(wave.size, len(payload))
                channel = WirelessChannel(sample_rate=4e6, snr_db=35., seed=100+i)
                iq = channel.apply(wave)
                frames = rx.receive(iq, .001, 1000+i)
                decoded = next(f for f in frames if f.header.sequence == sequence)
                self.assertEqual(decoded.payload, payload)
                self.assertEqual(decoded.received_ns, 1000+i)
                self.assertEqual(decoded.header.modulation, modulation)
                self.assertEqual(decoded.header.coding, coding)
                fec = BitPipeline(coding).fec
                self.assertEqual((decoded.header.information_bits, decoded.header.coded_bits),
                                 (fec.k, fec.n))

    def test_admission_and_no_false_delivery(self):
        port = ReferencePhyPort(MacLimits(max_pdu_bytes=8))
        with self.assertRaisesRegex(ValueError, "PDU limit"):
            port.encode(PhyTxRequest(bytes(9), 0, "QPSK", "none", 4e6))
        with self.assertRaisesRegex(ValueError, "sample rate mismatch"):
            port.encode(PhyTxRequest(b"x", 0, "QPSK", "none", 2e6))
        self.assertEqual(port.receive(np.empty(0, complex), .001, 0), ())
        self.assertEqual(port.receive(np.zeros(2048, complex), .001, 0), ())
        tx = ReferencePhyPort()
        wave = tx.encode(PhyTxRequest(bytes(9), 1, "QPSK", "none", 4e6))
        self.assertEqual(port.receive(wave, .001, 5), ())
        for iq, variance, stamp in ((np.array([np.nan]), .001, 0),
                                    (np.zeros((2,2)), .001, 0),
                                    (np.zeros(2), 0., 0),
                                    (np.zeros(2), .01, -1)):
            with self.subTest(variance=variance, stamp=stamp), self.assertRaises(ValueError):
                port.receive(iq, variance, stamp)


if __name__ == "__main__":
    unittest.main()
