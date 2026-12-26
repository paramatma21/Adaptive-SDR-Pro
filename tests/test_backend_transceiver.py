import numpy as np
import pytest
from adaptive_sdr.phy.backend_transceiver import BackendTransmitter,BackendReceiver
from adaptive_sdr.phy.papr_transmitter import PAPRTransmitter
from adaptive_sdr.phy.transceiver_config import MODULATIONS,CODINGS

@pytest.mark.parametrize("mod",list(MODULATIONS))
@pytest.mark.parametrize("code",sorted(CODINGS))
def test_cpu(mod,code):
    x=BackendTransmitter().encode(b"FFT",mod,code)
    np.testing.assert_allclose(x,PAPRTransmitter().encode(b"FFT",mod,code),atol=1e-12)
    assert BackendReceiver().decode_aligned(x.ravel())[1]==b"FFT"

@pytest.mark.parametrize("mod",["QPSK","64QAM","1024QAM"])
def test_cuda(mod):
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x=BackendTransmitter(backend="cuda").encode(b"GPU",mod,"ldpc")
    np.testing.assert_allclose(x,BackendTransmitter().encode(b"GPU",mod,"ldpc"),atol=1e-10)
    assert BackendReceiver(backend="cuda").decode_aligned(x.ravel())[1]==b"GPU"

def test_papr():
    x=BackendTransmitter(ratio_db=9).encode(b"PAPR")
    assert BackendReceiver().decode_aligned(x.ravel())[1]==b"PAPR"

def test_auto():
    x=np.r_[np.zeros(37),BackendTransmitter().encode(b"auto").ravel()]
    assert BackendReceiver().receive(x)[0].payload==b"auto"

def test_invalid():
    with pytest.raises(ValueError): BackendTransmitter(backend="invalid")
    with pytest.raises(ValueError): BackendReceiver(backend="invalid")
