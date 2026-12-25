"""Shortened GF(256) Reed–Solomon blocks using reedsolo."""
from reedsolo import RSCodec, ReedSolomonError
from threading import RLock

_LOCK=RLock()

class ReedSolomon:
    def __init__(self,parity=32):
        if not isinstance(parity,int) or not 1<=parity<255:
            raise ValueError("invalid parity length")
        self.parity=parity
        self.max_payload=255-parity
        with _LOCK:
            self.codec=RSCodec(parity,nsize=255)

    def encode(self,payload):
        if not isinstance(payload,(bytes,bytearray)) or not 1<=len(payload)<=self.max_payload:
            raise ValueError("invalid payload block")
        with _LOCK:
            return bytes(self.codec.encode(payload))

    def decode(self,frame,erasures=()):
        if not isinstance(frame,(bytes,bytearray)) or not self.parity<len(frame)<=255:
            raise ValueError("invalid encoded block")
        positions=list(erasures)
        if len(set(positions))!=len(positions) or any(not isinstance(i,int) or not 0<=i<len(frame) for i in positions):
            raise ValueError("invalid erasure positions")
        with _LOCK:
            payload,_,corrected=self.codec.decode(frame,erase_pos=positions)
        return bytes(payload),len(corrected)
