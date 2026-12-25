import numpy as np
import pytest
from adaptive_sdr.phy.channel_estimation import estimate_ls,estimate_lmmse,interpolate_pilots


@pytest.mark.parametrize("taps",[1,3,8])
def test_ls(taps):
    rng=np.random.default_rng(42)
    p=rng.choice([-1,1],128)
    h=rng.normal(size=taps)+1j*rng.normal(size=taps)
    np.testing.assert_allclose(estimate_ls(p,np.convolve(p,h),taps),h,atol=1e-10)


def test_lmmse():
    p=np.ones(4)
    y=p*(1+2j)
    np.testing.assert_allclose(estimate_lmmse(p,y,noise_variance=1,channel_variance=1),[0.8+1.6j])


def test_noisy_prior():
    rng=np.random.default_rng(42)
    ls=mm=0.0
    p=np.ones(4)
    for _ in range(500):
        h=(rng.normal()+1j*rng.normal())/np.sqrt(2)
        y=p*h+(rng.normal(size=4)+1j*rng.normal(size=4))*np.sqrt(2)
        ls+=abs(estimate_ls(p,y)[0]-h)**2
        mm+=abs(estimate_lmmse(p,y,noise_variance=4)[0]-h)**2
    assert mm<ls


def test_interpolation():
    np.testing.assert_allclose(interpolate_pilots([0,4],[1,3+2j],5),1+np.arange(5)*(0.5+0.5j))


def test_invalid():
    with pytest.raises(ValueError):
        estimate_ls([0,0],[0,0])
    with pytest.raises(ValueError):
        estimate_lmmse([1],[1],noise_variance=0)
    with pytest.raises(ValueError):
        interpolate_pilots([2,1],[1,2],3)
