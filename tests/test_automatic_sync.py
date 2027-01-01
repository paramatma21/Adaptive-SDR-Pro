import numpy as np
import pytest
from adaptive_sdr.phy.automatic_sync import AutomaticSync
from adaptive_sdr.phy.advanced_ofdm_tx import AdvancedOFDMTransmitter

@pytest.mark.parametrize("offset",[0,37,211])
@pytest.mark.parametrize("cfo",[-50000,-12000,0,18000,50000])
def test_sync(offset,cfo):
    fs=4e6
    x=AdvancedOFDMTransmitter().encode(b"SDR").ravel()
    y=np.r_[np.zeros(offset),x]
    y=y*np.exp(2j*np.pi*cfo*np.arange(len(y))/fs)
    s=AutomaticSync()
    d=s.detect(y)
    assert [a.index for a in d]==[offset]
    assert d[0].cfo_hz==pytest.approx(cfo,abs=1e-6)
    z=s.correct(y,d[0])
    np.testing.assert_allclose(z,x*np.exp(2j*np.pi*cfo*offset/fs),atol=1e-9)

def test_noise():
    rng=np.random.default_rng(4)
    assert AutomaticSync().detect(rng.normal(size=2048)+1j*rng.normal(size=2048))==[]

def test_noisy_sync():
    rng=np.random.default_rng(7)
    x=np.r_[np.zeros(41),AdvancedOFDMTransmitter().encode(b"SDR").ravel()]
    y=x*np.exp(2j*np.pi*21000*np.arange(len(x))/4e6)
    y+=0.02*(rng.normal(size=len(y))+1j*rng.normal(size=len(y)))
    d=AutomaticSync().detect(y)
    assert [a.index for a in d]==[41]
    assert d[0].cfo_hz==pytest.approx(21000,abs=1000)

def test_empty():
    assert AutomaticSync().detect([])==[]

@pytest.mark.parametrize("fs",[0,-1,float("nan")])
def test_invalid_rate(fs):
    with pytest.raises(ValueError): AutomaticSync(sample_rate=fs)


def test_sync_multiple_frames_with_different_cfo():
    fs = 4e6
    tx = AdvancedOFDMTransmitter()
    first = tx.encode(b"first").ravel()
    second = tx.encode(b"second").ravel()
    gap = np.zeros(23)
    first_cfo = first * np.exp(2j * np.pi * 18000 * np.arange(len(first)) / fs)
    second_cfo = second * np.exp(2j * np.pi * -32000 * np.arange(len(second)) / fs)
    samples = np.r_[np.zeros(31), first_cfo, gap, second_cfo]
    detections = AutomaticSync(sample_rate=fs).detect(samples)
    expected_second = 31 + len(first) + len(gap)
    assert [item.index for item in detections] == [31, expected_second]
    assert detections[0].cfo_hz == pytest.approx(18000, abs=1e-6)
    assert detections[1].cfo_hz == pytest.approx(-32000, abs=1e-6)


def test_sync_cfo_at_ambiguity_boundary():
    fs = 4e6
    x = AdvancedOFDMTransmitter().encode(b"edge").ravel()
    for cfo in (-0.95 * fs / 64, 0.95 * fs / 64):
        samples = x * np.exp(2j * np.pi * cfo * np.arange(len(x)) / fs)
        detection = AutomaticSync(sample_rate=fs).detect(samples)
        assert [item.index for item in detection] == [0]
        assert detection[0].cfo_hz == pytest.approx(cfo, abs=1e-6)


def test_sync_known_channel_sounding_probe():
    from adaptive_sdr.intelligence.channel_features import probe_waveform

    detections = AutomaticSync().detect(probe_waveform())
    assert [item.index for item in detections] == [0]
    assert detections[0].cfo_hz == pytest.approx(0.0, abs=1e-9)
    assert detections[0].score == pytest.approx(1.0, abs=1e-12)
