from dataclasses import replace
import struct
import unittest
import zlib

import numpy as np

from adaptive_sdr.mac.architecture import DeliveryPolicy, MacLimits, PhyRxIndication, PhyTxRequest
from adaptive_sdr.mac.addressing import AddressDisposition, AddressFilter, AddressedMacPort
from adaptive_sdr.mac.packet import (
    BROADCAST_ADDRESS, MAC_HEADER_BYTES, MAC_OVERHEAD_BYTES, MacPacket,
    MacPacketCodec, MacPacketError, PacketKind)
from adaptive_sdr.phy.advanced_channel import WirelessChannel
from adaptive_sdr.phy.advanced_frame import FrameHeader


def data(source=1, destination=2, packet_id=3, stream_id=4, payload=b"hello",
         policy=DeliveryPolicy.RELIABLE):
    return MacPacket(source, destination, packet_id, stream_id, PacketKind.DATA, policy, payload)


def with_crc(raw):
    return raw + struct.pack("!I", zlib.crc32(raw) & 0xffffffff)


def indication(wire, seq=0):
    return PhyRxIndication(FrameHeader("QPSK", "none", seq, len(wire), 8, 8),
                           wire, 10, 0, 0.)


class TestMacPacketAddressing(unittest.TestCase):
    def test_wire_format_golden_and_roundtrip(self):
        codec = MacPacketCodec()
        p = data(0x01020304, 0x05060708, 0x1112131415161718, 0x21222324, b"xy")
        # Known network-byte-order bytes, independent of the encoder.
        header = bytes.fromhex("414d414301010001010203040506070811121314151617182122232400000002")
        self.assertEqual(len(header), MAC_HEADER_BYTES)
        wire = codec.encode(p)
        self.assertEqual(wire, with_crc(header+b"xy"))
        self.assertEqual(codec.decode(wire), p)
        self.assertEqual(p.identity, (p.source, p.packet_id))
        self.assertEqual(p.wire_size, len(wire))

    def test_control_broadcast_and_limits(self):
        codec = MacPacketCodec(MacLimits(max_pdu_bytes=40))
        self.assertEqual(codec.max_body_bytes, 4)
        p = MacPacket(1, BROADCAST_ADDRESS, 0, 0, PacketKind.CONTROL,
                      DeliveryPolicy.BEST_EFFORT, b"")
        self.assertEqual(codec.decode(codec.encode(p)), p)
        self.assertTrue(p.broadcast)
        self.assertEqual(len(codec.encode(data(payload=b"1234"))), 40)
        with self.assertRaisesRegex(MacPacketError, "configured limit"):
            codec.encode(data(payload=b"12345"))
        with self.assertRaises(ValueError):
            MacPacketCodec(MacLimits(max_pdu_bytes=MAC_OVERHEAD_BYTES))
        with self.assertRaises(MacPacketError):
            codec.decode(MacPacketCodec().encode(data(payload=b"12345")))

    def test_invalid_fields(self):
        for change in (dict(source=0), dict(source=BROADCAST_ADDRESS),
                       dict(source=True), dict(destination=0), dict(destination=1),
                       dict(destination=BROADCAST_ADDRESS), dict(packet_id=-1),
                       dict(packet_id=2**64), dict(stream_id=2**32),
                       dict(kind=1), dict(policy="reliable"), dict(payload=b""),
                       dict(payload=bytearray(b"x"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(data(), **change)

    def test_corruption_and_parser_rejection(self):
        codec = MacPacketCodec()
        wire = codec.encode(data())
        raw = bytearray(wire[:-4])
        # Corrupt header or body but leave original CRC.
        for offset in (12, MAC_HEADER_BYTES, len(wire)-1):
            bad = bytearray(wire)
            bad[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(MacPacketError):
                codec.decode(bytes(bad))
        # Even a newly computed CRC does not validate unknown version/kind/flags.
        for offset, value in ((4, 2), (5, 99), (7, 0x80), (0, 0)):
            bad = raw.copy()
            bad[offset] = value
            with self.subTest(offset=offset), self.assertRaises(MacPacketError):
                codec.decode(with_crc(bad))
        invalid_length = raw.copy()
        invalid_length[31] += 1
        for bad in (wire[:-1], wire+b"x", with_crc(invalid_length), b"",
                    bytearray(wire), with_crc(bytes(raw[:8])+bytes(4)+bytes(raw[12:]))):
            with self.subTest(bad_len=len(bad)), self.assertRaises(MacPacketError):
                codec.decode(bad)

    def test_address_filter_and_accounting(self):
        f = AddressFilter(2)
        broadcast = data(source=1, destination=BROADCAST_ADDRESS, policy=DeliveryPolicy.BEST_EFFORT)
        self.assertEqual(f.classify(data()), AddressDisposition.LOCAL)
        self.assertEqual(f.classify(data(destination=3)), AddressDisposition.FOREIGN)
        self.assertEqual(f.classify(data(source=2, destination=1)), AddressDisposition.SELF_SOURCE)
        self.assertEqual(f.classify(broadcast), AddressDisposition.BROADCAST)
        self.assertEqual(AddressFilter(2, False).classify(broadcast), AddressDisposition.BROADCAST_BLOCKED)
        port = AddressedMacPort(2, allow_broadcast=False)
        items = [data(), data(destination=3), data(source=2, destination=1), broadcast]
        frames = [indication(port.codec.encode(p), i) for i, p in enumerate(items)]
        frames.append(indication(b"bad", 4))
        result = port.admit(frames)
        self.assertEqual(result.decoded_phy_pdus, 5)
        self.assertEqual(tuple(x.packet for x in result.accepted), (items[0],))
        self.assertEqual((result.malformed, result.foreign, result.self_source, result.broadcast_blocked),
                         (1, 1, 1, 1))
        with self.assertRaisesRegex(ValueError, "local address"):
            port.prepare_tx(data(), 1, "QPSK", "none")
        # Address stage deliberately does not implement deduplication.
        self.assertEqual(len(port.admit([frames[0], frames[0]]).accepted), 2)

    def test_actual_bidirectional_ofdm_and_wrong_destination(self):
        a, b = AddressedMacPort(11), AddressedMacPort(22)
        for i, (tx, rx, packet, modulation, coding) in enumerate((
                (a, b, data(11, 22, 100, 7, b"image data"), "QPSK", "repetition"),
                (b, a, data(22, 11, 101, 8, b"audio data"), "16QAM", "convolutional"))):
            iq = tx.encode(packet, 99+i, modulation, coding)
            channel = WirelessChannel(sample_rate=4e6, snr_db=35., seed=900+i)
            result = rx.receive(channel.apply(iq), .001, 1000+i)
            self.assertEqual([r.packet for r in result.accepted], [packet])
            self.assertEqual(result.accepted[0].phy.header.sequence, 99+i)
            self.assertEqual(result.accepted[0].disposition, AddressDisposition.LOCAL)
            self.assertEqual(result.decoded_phy_pdus, 1)
        foreign = data(11, 33, 102, 7, b"not for B")
        result = b.receive(a.encode(foreign, 40, "QPSK", "none"), .001, 100)
        self.assertFalse(result.accepted)
        self.assertEqual(result.foreign, 1)

    def test_real_phy_valid_but_mac_crc_invalid(self):
        a, b = AddressedMacPort(1), AddressedMacPort(2)
        wire = bytearray(a.codec.encode(data()))
        wire[-1] ^= 1
        # The PHY computes a valid CRC over this invalid MAC packet.
        wave = a.phy.encode(PhyTxRequest(bytes(wire), 77, "QPSK", "none", 4e6))
        self.assertEqual(len(b.phy.receive(wave, .001, 100)), 1)
        result = b.receive(wave, .001, 100)
        self.assertFalse(result.accepted)
        self.assertEqual(result.malformed, 1)
        self.assertEqual(result.decoded_phy_pdus, 1)
        empty = b.receive(np.empty(0, complex), .001, 100)
        self.assertEqual(empty.decoded_phy_pdus, 0)


if __name__ == "__main__":
    unittest.main()
