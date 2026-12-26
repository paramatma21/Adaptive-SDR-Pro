import numpy as np
import pytest
from adaptive_sdr.phy.common_modulation import Modulation
from adaptive_sdr.phy.transceiver_config import MODULATIONS

@pytest.mark.parametrize("name",list(MODULATIONS))
def test_roundtrip(name):
    m=Modulation(name)
    bits=m.labels.ravel()
    x=m.modulate(bits)
    np.testing.assert_array_equal(m.hard(x).ravel(),bits)
    assert np.mean(abs(x)**2)==pytest.approx(1)
    assert len(np.unique(x))==len(x)

@pytest.mark.parametrize("name",list(MODULATIONS))
def test_soft(name):
    m=Modulation(name)
    x=m.modulate(m.labels.ravel())
    np.testing.assert_array_equal(m.soft(x,0.001)<0,m.labels)

@pytest.mark.parametrize("name",["BPSK","QPSK","8PSK"])
def test_psk_gray(name):
    m=Modulation(name)
    order=np.argsort(np.angle(m.constellation))
    b=m.labels[order]
    assert np.all(np.sum(b!=np.roll(b,1,axis=0),axis=1)==1)

@pytest.mark.parametrize("name",[n for n in MODULATIONS if n.endswith("QAM")])
def test_qam_gray(name):
    m=Modulation(name)
    d=abs(m.constellation[:,None]-m.constellation)
    d[d==0]=np.inf
    i,j=np.where(np.isclose(d,d.min()))
    assert np.all(np.sum(m.labels[i]!=m.labels[j],axis=1)==1)

def test_invalid():
    with pytest.raises(ValueError):
        Modulation("unknown")
    m=Modulation("QPSK")
    with pytest.raises(ValueError):
        m.modulate([1])
    with pytest.raises(ValueError):
        m.modulate([0,2])
    with pytest.raises(ValueError):
        m.hard([np.nan])
