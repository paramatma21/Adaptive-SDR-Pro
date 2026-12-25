import numpy as np
import pytest
from adaptive_sdr.phy.advanced_equalizer import DecisionFeedbackEqualizer,ConstantModulusEqualizer


def test_dfe():
    x=np.random.default_rng(42).choice([-1,1],4000)
    y=np.convolve(x,[1,0.5j])[:len(x)]
    a=DecisionFeedbackEqualizer(1,1)
    a.process(y[:3000],x[:3000])
    z=a.process(y[3000:],adapt=False)
    np.testing.assert_allclose(z,x[3000:],atol=1e-5)


@pytest.mark.parametrize("amplitude",[0.5,1.5])
def test_cma(amplitude):
    x=np.random.default_rng(42).choice([1,-1,1j,-1j],8000)
    a=ConstantModulusEqualizer(1,step=0.005)
    y=a.process(amplitude*x)
    np.testing.assert_allclose(abs(y[-100:]),1,atol=1e-5)


@pytest.mark.parametrize("factory",[DecisionFeedbackEqualizer,ConstantModulusEqualizer])
def test_streaming(factory):
    x=np.random.default_rng(42).choice([-1,1],500)*0.8
    a=factory()
    y=a.process(x)
    b=factory()
    np.testing.assert_allclose(np.r_[b.process(x[:127]),b.process(x[127:])],y)


def test_invalid():
    with pytest.raises(ValueError):
        DecisionFeedbackEqualizer(0)
    with pytest.raises(ValueError):
        ConstantModulusEqualizer(step=0)
