"""Sequence-numbered, timestamped media chunks and a fixed-delay jitter buffer (not wired to the radio)."""
import struct

HEAD = struct.Struct(">IQ")              # sequence, timestamp in microseconds


def pack(seq, ts_us, chunk):
    return HEAD.pack(seq, ts_us) + chunk


class JitterBuffer:
    def __init__(self, delay_us=100_000, period_us=20_000):
        self.delay, self.period = delay_us, period_us
        self.items, self.next, self.base = {}, 0, None
        self.lost = self.late = self.played = 0
        self.latencies = []

    def push(self, packet, now_us):
        seq, ts = HEAD.unpack(packet[:HEAD.size])
        if self.base is None:
            self.base = now_us + self.delay - seq * self.period
        if seq < self.next:
            self.late += 1
        else:
            self.items[seq] = (ts, packet[HEAD.size:])

    def pop_due(self, now_us):
        out = []
        while self.base is not None and self.base + self.next * self.period <= now_us:
            item = self.items.pop(self.next, None)
            if item is None:
                self.lost += 1
            else:
                self.played += 1
                self.latencies.append(now_us - item[0])
            out.append(None if item is None else item[1])
            self.next += 1
        return out
