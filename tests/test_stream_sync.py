import numpy as np
import pytest
from adaptive_sdr.phy.stream_sync import StreamingPreambleDetector,StreamingFrequencyCorrector


@pytest.mark.parametrize("size",[1,17,64,300])
def test_detection(size):
    rng=np.random.default_rng(42)
    p=rng.choice([-1,1],64)+1j*rng.choice([-1,1],64)
    x=np.r_[np.zeros(33),p,np.zeros(91),p,np.zeros(20)]
    a=StreamingPreambleDetector(p,0.99)
    events=[]
    for i in range(0,len(x),size):
        events.extend(a.process(x[i:i+size]))
    assert [i for i,_ in events]==[33,188]
    assert len(a.tail)==63


def test_frequency_update():
    a=StreamingFrequencyCorrector(4e6,1000)
    t=np.arange(100)
    x=np.exp(2j*np.pi*1000*t/4e6)
    np.testing.assert_allclose(a.process(x),1,atol=1e-12)
    a.set_offset(-2000)
    y=np.exp(2j*np.pi*(1000*100-2000*t)/4e6)
    np.testing.assert_allclose(a.process(y),1,atol=1e-12)


def test_invalid():
    with pytest.raises(ValueError):
        StreamingPreambleDetector([0])
    with pytest.raises(ValueError):
        StreamingFrequencyCorrector(0)
