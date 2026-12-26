import pytest
from adaptive_sdr.phy.transceiver_config import TransceiverConfig,MODULATIONS

@pytest.mark.parametrize("mod,bits",list(MODULATIONS.items()))
def test_modulation(mod,bits):
    c=TransceiverConfig(modulation=mod)
    assert c.bits_per_symbol==bits
    assert c.nominal_information_bits_per_symbol==pytest.approx(bits/3)

@pytest.mark.parametrize("waveform",["ofdm","single_carrier"])
def test_roundtrip(waveform):
    c=TransceiverConfig(waveform=waveform,sample_rate=1e6,fft_size=128,cp_length=32)
    assert TransceiverConfig.from_dict(c.to_dict())==c

@pytest.mark.parametrize("kwargs",[
    {"waveform":"unknown"},{"modulation":"unknown"},{"coding":"unknown"},
    {"code_rate":0},{"code_rate":1.1},{"coding":"none"},
    {"sample_rate":0},{"sample_rate":float("nan")},{"fft_size":63},
    {"cp_length":65},{"samples_per_symbol":0},{"backend":"unknown"}
])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        TransceiverConfig(**kwargs)

def test_uncoded():
    assert TransceiverConfig(coding="none",code_rate=1).nominal_information_bits_per_symbol==2
