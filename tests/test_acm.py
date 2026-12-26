import pytest
from adaptive_sdr.phy.acm import Profile,select_profile

P=[Profile("bpsk",1,"conv",0.5),Profile("qpsk",2,"conv",0.5),Profile("qam64",6,"ldpc",0.75)]

@pytest.mark.parametrize("q,expected",[
    ([0.99,0.8,0.1],"bpsk"),
    ([0.99,0.95,0.7],"qpsk"),
    ([0.99,0.98,0.95],"qam64"),
    ([0.8,0.7,0.2],None),
    ([0.9,0.8,0.1],"bpsk"),
])
def test_selection(q,expected):
    d=select_profile(P,dict(zip([p.name for p in P],q)))
    assert (d.profile.name if d else None)==expected

def test_goodput():
    d=select_profile(P,{"bpsk":1,"qpsk":1,"qam64":0.95})
    assert d.expected_goodput==pytest.approx(4.275)

def test_coding_choice():
    p=[Profile("strong",4,"conv",0.5),Profile("weak",4,"conv",0.75)]
    assert select_profile(p,{"strong":0.99,"weak":0.8}).profile.name=="strong"
    assert select_profile(p,{"strong":0.99,"weak":0.95}).profile.name=="weak"

def test_expected_goodput_not_raw_rate():
    p=[Profile("a",2,"none",1),Profile("b",3,"code",0.7)]
    assert select_profile(p,{"a":1,"b":0.9}).profile.name=="a"

@pytest.mark.parametrize("rate",[0,-1,1.1,float("nan")])
def test_invalid_rate(rate):
    with pytest.raises(ValueError):
        Profile("a",2,"code",rate)

@pytest.mark.parametrize("q",[-0.1,1.1,float("nan")])
def test_invalid_probability(q):
    with pytest.raises(ValueError):
        select_profile(P,{"bpsk":q,"qpsk":1,"qam64":1})

def test_invalid_configuration():
    with pytest.raises(ValueError):
        select_profile(P,{"bpsk":1})
    with pytest.raises(ValueError):
        select_profile(P,{"bpsk":1,"qpsk":1,"qam64":1},0)
    with pytest.raises(ValueError):
        select_profile([P[0],P[0]],{"bpsk":1})
