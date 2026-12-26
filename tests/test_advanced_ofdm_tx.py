import numpy as np
import pytest
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter
from adaptive_sdr.phy.advanced_frame import FrameHeader,HEADER_SIZE
from adaptive_sdr.phy.bit_pipeline import BitPipeline
from adaptive_sdr.phy.common_modulation import Modulation
from adaptive_sdr.phy.transceiver_config import MODULATIONS,CODINGS
from adaptive_sdr.phy.ofdm_framing import remove_cp

@pytest.mark.parametrize("mod",list(MODULATIONS))
@pytest.mark.parametrize("code",sorted(CODINGS))
def test_aligned_reference_recovery(mod,code):
    t=AdvancedOFDMTransmitter()
    payload=b"SDR"
    x=t.encode(payload,mod,code,sequence=7)
    assert x.shape[1]==80
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[0,16:48],x[0,48:80],atol=1e-12)
    freq=t.ofdm.demodulate(remove_cp(x[2:],16,64))
    data,pilots=t.allocation.extract(freq)
    np.testing.assert_allclose(pilots,1,atol=1e-12)
    nh=(HEADER_SIZE*8*3+len(t.data_bins)-1)//len(t.data_bins)
    hb=Modulation("BPSK").hard(data[:nh]).ravel()[:HEADER_SIZE*8*3]
    h=FrameHeader.decode(np.packbits(hb.reshape(-1,3).sum(axis=1)>=2).tobytes())
    assert (h.modulation,h.coding,h.sequence)==(mod,code,7)
    p=BitPipeline(code)
    llr=Modulation(mod).soft(data[nh:],0.001).ravel()[:p.encoded_length((len(payload)+4)*8)]
    recovered=np.packbits(p.decode(llr,(len(payload)+4)*8)).tobytes()
    from adaptive_sdr.phy.advanced_frame import decode_frame
    assert decode_frame(h.encode()+recovered)==(h,payload)

@pytest.mark.parametrize("n,cp",[(16,0),(32,8),(128,32)])
def test_sizes(n,cp):
    t=AdvancedOFDMTransmitter(n,cp)
    x=t.encode(b"")
    assert x.shape[1]==n+cp
    if cp: np.testing.assert_allclose(x[:,:cp],x[:,-cp:])

@pytest.mark.parametrize("n,cp",[(15,0),(64,-1),(64,65)])
def test_invalid(n,cp):
    with pytest.raises(ValueError): AdvancedOFDMTransmitter(n,cp)
