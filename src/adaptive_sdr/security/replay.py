"""Bounded sliding replay window for authenticated packet sequence numbers."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReplaySnapshot:
    highest_sequence: int
    accepted: int
    duplicates: int
    stale: int


class ReplayWindow:
    def __init__(self, width: int = 1024):
        if type(width) is not int or not 1 <= width <= 65536:
            raise ValueError("replay window width must be in [1, 65536]")
        self.width = width
        self._mask = (1 << width) - 1
        self._highest = 0
        self._bits = 0
        self._accepted = self._duplicates = self._stale = 0

    def would_accept(self, sequence: int) -> bool:
        if type(sequence) is not int or not 1 <= sequence < 2**64:
            return False
        if sequence > self._highest:
            return True
        delta = self._highest - sequence
        return delta < self.width and not (self._bits & (1 << delta))

    def accept(self, sequence: int) -> bool:
        if type(sequence) is not int or not 1 <= sequence < 2**64:
            self._stale += 1
            return False
        if sequence > self._highest:
            shift = sequence - self._highest
            self._bits = ((self._bits << shift) & self._mask) if shift < self.width else 0
            self._bits |= 1
            self._highest = sequence
            self._accepted += 1
            return True
        delta = self._highest - sequence
        if delta >= self.width:
            self._stale += 1
            return False
        bit = 1 << delta
        if self._bits & bit:
            self._duplicates += 1
            return False
        self._bits |= bit
        self._accepted += 1
        return True

    def snapshot(self) -> ReplaySnapshot:
        return ReplaySnapshot(self._highest, self._accepted, self._duplicates, self._stale)
