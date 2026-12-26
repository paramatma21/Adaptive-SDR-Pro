import csv
import numpy as np
import pytest
from adaptive_sdr.phy.link_benchmark import bit_error_rate,evm_rms,benchmark_link,benchmark_symbols,write_results
from adaptive_sdr.phy.advanced_channel import WirelessChannel

def test_metrics():
    assert bit_error_rate([0,1,0,1],[0,0,0,1])==.25
    assert evm_rms([1,1j],[1.1,1.1j])==pytest.approx(.1)

@pytest.mark.parametrize("mod",["BPSK","QPSK","16QAM","64QAM","256QAM","1024QAM"])
def test_symbols(mod):
    a=benchmark_symbols(mod,0,2000)
    b=benchmark_symbols(mod,40,2000)
    assert b["ber"]<=a["ber"]
    assert b["evm_rms"]<a["evm_rms"]

@pytest.mark.parametrize("receiver",["aware","baseline"])
def test_link(receiver):
    r=benchmark_link("QPSK","repetition",packets=2,payload_bytes=8,receiver=receiver)
    assert r.successful==2 and r.per==0
    assert r.goodput_bps==r.offered_bps>0
    assert r.processing_seconds>0

def test_papr():
    r=benchmark_link(packets=1,payload_bytes=8,ratio_db=9)
    assert r.successful==1

def test_csv(tmp_path):
    p=tmp_path/"results.csv"
    write_results(p,[benchmark_symbols("QPSK",20,100)])
    with p.open() as f:
        assert next(csv.DictReader(f))["modulation"]=="QPSK"

def test_noisy():
    r=benchmark_link(channel=WirelessChannel(snr_db=35),packets=2,payload_bytes=8)
    assert r.successful==2

def test_invalid():
    with pytest.raises(ValueError): bit_error_rate([],[])
    with pytest.raises(ValueError): evm_rms([0],[0])
    with pytest.raises(ValueError): benchmark_link(packets=0)
    with pytest.raises(ValueError): benchmark_symbols("QPSK",20,0)
