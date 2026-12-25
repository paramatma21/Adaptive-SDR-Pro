"""Small binary block-code references with bounded-distance decoding."""
import numpy as np
from itertools import combinations


def _bits(x,n):
    a=np.asarray(x)
    if a.ndim!=1 or len(a)!=n or not np.isin(a,[0,1]).all():
        raise ValueError("invalid binary block")
    return a.astype(np.uint8)


def hamming_encode(bits):
    d=_bits(bits,4)
    c=np.zeros(7,dtype=np.uint8)
    c[[2,4,5,6]]=d
    for p in (1,2,4):
        c[p-1]=sum(int(c[i-1]) for i in range(1,8) if i&p)%2
    return c


def hamming_decode(bits):
    c=_bits(bits,7)
    syndrome=0
    for i,b in enumerate(c,1):
        if b:
            syndrome^=i
    if syndrome:
        c[syndrome-1]^=1
    return c[[2,4,5,6]],syndrome!=0


# Primitive narrow-sense BCH(15,7,5), generator x^8+x^7+x^6+x^4+1.
_G=0x1d1

def _remainder(v):
    while v.bit_length()>8:
        v^=_G<<(v.bit_length()-9)
    return v

def _integer(bits):
    v=0
    for b in bits:
        v=(v<<1)|int(b)
    return v

def _array(v,n):
    return np.array([(v>>i)&1 for i in range(n-1,-1,-1)],dtype=np.uint8)

def bch_encode(bits):
    v=_integer(_bits(bits,7))<<8
    return _array(v^_remainder(v),15)

_SYNDROMES={0:0}
for weight in (1,2):
    for positions in combinations(range(15),weight):
        mask=sum(1<<p for p in positions)
        _SYNDROMES[_remainder(mask)]=mask

def bch_decode(bits):
    v=_integer(_bits(bits,15))
    s=_remainder(v)
    if s not in _SYNDROMES:
        raise ValueError("uncorrectable syndrome")
    mask=_SYNDROMES[s]
    return _array((v^mask)>>8,7),mask.bit_count()
