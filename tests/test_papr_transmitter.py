import numpy as np
import pytest
from adaptive_sdr.phy.papr_transmitter import PAPRTransmitter
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.advanced_frame import HEADER_SIZE
from adaptive_sdr.phy.ofdm_framing import remove_cp
from adaptive_sdr.phy.papr import papr_db
from adaptive_sdr.phy.channel_aware_rx import ChannelAwareOFDMReceiver

def test_disabled():
    np.testing.assert_array_equal(PAPRTransmitter().encode(b"test"),AdvancedOFDMTransmitter().encode(b"test"))

@pytest.mark.parametrize("mod",["BPSK","QPSK","16QAM","64QAM","256QAM","1024QAM"])
@pytest.mark.parametrize("ratio",[3,6,9])
def test_constraints(mod,ratio):
    t=PAPRTransmitter(ratio_db=ratio)
    a=AdvancedOFDMTransmitter().encode(bytes(range(64)),mod)
    b=t.encode(bytes(range(64)),mod)
    start=2+(HEADER_SIZE*24+len(t.data_bins)-1)//len(t.data_bins)
    np.testing.assert_array_equal(a[:start],b[:start])
    x=remove_cp(a[start:],16,64)
    y=remove_cp(b[start:],16,64)
    assert np.all(papr_db(y)<=papr_db(x)+1e-10)
    f=t.ofdm.demodulate(x)
    g=t.ofdm.demodulate(y)
    fixed=np.ones(64,bool)
    fixed[np.asarray(t.data_bins)%64]=False
    np.testing.assert_allclose(f[:,fixed],g[:,fixed],atol=1e-12)
    np.testing.assert_allclose(b[start:,:16],b[start:,-16:],atol=1e-12)

def test_reduction():
    t=PAPRTransmitter(ratio_db=3)
    a=AdvancedOFDMTransmitter().encode(bytes(range(128)))
    b=t.encode(bytes(range(128)))
    start=2+(HEADER_SIZE*24+len(t.data_bins)-1)//len(t.data_bins)
    assert np.any(papr_db(remove_cp(b[start:],16,64))<papr_db(remove_cp(a[start:],16,64))-1e-5)

@pytest.mark.parametrize("mod",["BPSK","QPSK","16QAM"])
def test_recovery(mod):
    x=PAPRTransmitter(ratio_db=9).encode(b"test PAPR",mod)
    assert ChannelAwareOFDMReceiver().decode_aligned(x.ravel())[1]==b"test PAPR"

@pytest.mark.parametrize("kwargs",[{"ratio_db":-1},{"ratio_db":np.nan},{"iterations":0}])
def test_invalid(kwargs):
    with pytest.raises(ValueError): PAPRTransmitter(**kwargs)
