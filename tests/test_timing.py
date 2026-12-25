import numpy as np
import pytest
from adaptive_sdr.phy.timing import TimingRecovery


@pytest.mark.parametrize("method",["gardner","mm"])
def test_constant(method):
    loop=TimingRecovery(4,method)
    y=loop.process(np.ones(401))
    np.testing.assert_allclose(y,1)
    assert len(y)==100


@pytest.mark.parametrize("method",["gardner","mm"])
def test_streaming(method):
    x=np.random.default_rng(42).normal(size=1000)
    a=TimingRecovery(4,method,initial=0.3).process(x)
    loop=TimingRecovery(4,method,initial=0.3)
    b=np.concatenate([loop.process(v) for v in np.array_split(x,17)])
    np.testing.assert_allclose(a,b,atol=1e-10)


@pytest.mark.parametrize("method",["gardner","mm"])
def test_aligned_bpsk(method):
    b=np.random.default_rng(42).choice([-1,1],100)
    # Symmetric triangular pulses with zero midpoint at transitions.
    x=np.interp(np.arange(397),np.arange(100)*4,b)
    y=TimingRecovery(4,method).process(x)
    np.testing.assert_array_equal(np.sign(y.real),b[:len(y)])


def test_invalid():
    with pytest.raises(ValueError):
        TimingRecovery(1)
