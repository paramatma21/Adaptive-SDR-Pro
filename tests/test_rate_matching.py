import numpy as np
import pytest
from adaptive_sdr.phy.rate_matching import RateMatcher,RateMatchedFEC
from adaptive_sdr.phy.common_fec import FEC
from adaptive_sdr.phy.bit_pipeline import BitPipeline
from adaptive_sdr.phy.transceiver_config import CODINGS

@pytest.mark.parametrize("name",sorted(CODINGS))
@pytest.mark.parametrize("repeat",[False,True])
def test_roundtrip(name,repeat):
    base=RateMatchedFEC(name)
    f=RateMatchedFEC(name,base.rate/2) if repeat else base
    b=np.random.default_rng(8).integers(0,2,f.k,dtype=np.uint8)
    c=f.encode(b)
    assert c.shape==(f.n,)
    np.testing.assert_array_equal(f.decode(20*(1-2*c.astype(float))),b)

def test_puncture():
    m=RateMatcher(8,4)
    np.testing.assert_array_equal(m.indices,[0,2,4,6])
    np.testing.assert_array_equal(m.recover([1,2,3,4]),[1,0,2,0,3,0,4,0])

def test_repetition():
    m=RateMatcher(3,6)
    np.testing.assert_array_equal(m.recover([1,2,3,4,5,6]),[3,7,11])

def test_punctured_repetition():
    f=RateMatchedFEC("repetition",0.5)
    b=np.arange(f.k)%2
    c=f.encode(b)
    assert f.rate==0.5
    np.testing.assert_array_equal(f.decode(10*(1-2*c.astype(float))),b)

@pytest.mark.parametrize("name",["hamming","bch","reed_solomon"])
def test_unsupported_puncture(name):
    with pytest.raises(ValueError): RateMatchedFEC(name,1)

@pytest.mark.parametrize("rate",[0,-1,1.1,float("nan")])
def test_invalid_rate(rate):
    with pytest.raises(ValueError): RateMatchedFEC("ldpc",rate)

def test_invalid_blocks():
    m=RateMatcher(4,6)
    with pytest.raises(ValueError): m.match([0,1])
    with pytest.raises(ValueError): m.recover([0]*5)
    with pytest.raises(ValueError): m.recover([float("nan")]*6)

@pytest.mark.parametrize("bad_value",[2,-1,float("nan"),"1"])
def test_binary_input_validation_rejects_non_bits(bad_value):
    bad=[0,1,0,1,0,1,0,1]
    bad[3]=bad_value
    with pytest.raises(ValueError): RateMatcher(8,8).match(bad)
    with pytest.raises(ValueError): FEC("none").encode(bad)
    with pytest.raises(ValueError): BitPipeline("none").encode(bad)

def test_invalid_lengths():
    with pytest.raises(ValueError): RateMatcher(0,4)
    with pytest.raises(ValueError): RateMatcher(4,0)
