import pytest
from adaptive_sdr.phy.adaptive_link import AdaptiveLink,LinkProfile,calibrate
from adaptive_sdr.phy.backend_transceiver import BackendReceiver

A=LinkProfile("BPSK","repetition")
B=LinkProfile("64QAM","ldpc")
TABLE={A:[(0,.95),(30,1)],B:[(0,.1),(30,1)]}

def test_selection():
    a=AdaptiveLink([A,B],TABLE)
    assert a.select(0,128).profile==A
    assert a.select(30,128).profile==B
    assert a.select(-10,128) is None

@pytest.mark.parametrize("snr",[0,30])
def test_recovery(snr):
    d,x=AdaptiveLink([A,B],TABLE).encode(b"adaptive"*16,snr,sequence=7)
    h,p=BackendReceiver().decode_aligned(x.ravel())
    assert p==b"adaptive"*16 and h.sequence==7
    assert h.modulation==d.profile.modulation and h.coding==d.profile.coding

def test_no_profile():
    assert AdaptiveLink([A,B],TABLE).encode(b"test",-10)==(None,None)

def test_predictor():
    a=AdaptiveLink([A,B],TABLE,predictor=lambda p,s,n:1 if p==B else 0)
    assert a.select(0,128).profile==B

def test_calibration():
    t=calibrate([A],[35],packets=2,payload_bytes=8)
    assert t[A]==[(35,1)]
    assert AdaptiveLink([A],t).select(35,8).profile==A

def test_rate():
    p=LinkProfile("QPSK","repetition",.5)
    d,x=AdaptiveLink([p],{p:[(20,1)]}).encode(b"rate",20)
    assert BackendReceiver().decode_aligned(x.ravel())[1]==b"rate"

@pytest.mark.parametrize("table",[{A:[]},{A:[(0,2)]},{A:[(0,.9),(0,1)]}])
def test_invalid_table(table):
    with pytest.raises(ValueError): AdaptiveLink([A],table)

def test_invalid_input():
    a=AdaptiveLink([A,B],TABLE)
    with pytest.raises(ValueError): a.select(0,0)
    with pytest.raises(ValueError): AdaptiveLink([A],TABLE,target_success=2)
    with pytest.raises(ValueError): AdaptiveLink([A],TABLE,predictor=lambda *args:2).select(0,8)
