import numpy as np
import pytest
from adaptive_sdr.phy.bit_pipeline import BitPipeline
from adaptive_sdr.phy.transceiver_config import CODINGS

@pytest.mark.parametrize("name",sorted(CODINGS))
@pytest.mark.parametrize("length",[1,37,129])
def test_roundtrip(name,length):
    p=BitPipeline(name)
    b=np.random.default_rng(9).integers(0,2,length,dtype=np.uint8)
    c=p.encode(b)
    assert len(c)==p.encoded_length(length)
    np.testing.assert_array_equal(p.decode(20*(1-2*c.astype(float)),length),b)

@pytest.mark.parametrize("rate",[0.2,0.5])
def test_rate(rate):
    p=BitPipeline("repetition",rate)
    b=np.arange(41)%2
    c=p.encode(b)
    np.testing.assert_array_equal(p.decode(10*(1-2*c.astype(float)),len(b)),b)

def test_burst():
    p=BitPipeline("repetition",0.1)
    b=np.arange(64)%2
    c=p.encode(b)
    llr=20*(1-2*c.astype(float))
    llr[10:14]*=-1
    np.testing.assert_array_equal(p.decode(llr,len(b)),b)

def test_reset():
    p=BitPipeline("hamming")
    b=np.zeros(37,dtype=np.uint8)
    np.testing.assert_array_equal(p.encode(b),p.encode(b))
    assert not np.array_equal(p.encode(b),BitPipeline("hamming",scrambler_seed=1).encode(b))

def test_empty():
    p=BitPipeline("none")
    assert p.encode([]).size==p.decode([],0).size==0

def test_invalid():
    p=BitPipeline("none")
    with pytest.raises(ValueError): p.encode([2])
    with pytest.raises(ValueError): p.decode([0],8)
    with pytest.raises(ValueError): p.decode([], -1)
    with pytest.raises(ValueError): BitPipeline("none",interleaver_seed=-1)
