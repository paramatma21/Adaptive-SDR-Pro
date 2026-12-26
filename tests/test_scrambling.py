import numpy as np
import pytest
from adaptive_sdr.phy.scrambling import Scrambler

@pytest.mark.parametrize("length",[0,1,127,128,1024])
def test_roundtrip(length):
    x=np.random.default_rng(42).integers(0,2,length,dtype=np.uint8)
    np.testing.assert_array_equal(Scrambler().descramble(Scrambler().scramble(x)),x)

def test_period():
    s=Scrambler()
    initial=s.state
    states=set()
    for _ in range(127):
        states.add(s.state)
        s.sequence(1)
    assert len(states)==127
    assert s.state==initial

def test_known_sequence():
    np.testing.assert_array_equal(Scrambler(3,(0,1),7).sequence(7),[1,1,1,0,0,1,0])

def test_streaming():
    x=np.arange(100)%2
    s=Scrambler()
    y=np.concatenate([s.scramble(x[:37]),s.scramble(x[37:])])
    np.testing.assert_array_equal(y,Scrambler().scramble(x))
    s.reset()
    np.testing.assert_array_equal(s.scramble(x),y)

def test_error_locality():
    x=np.zeros(128,dtype=np.uint8)
    y=Scrambler().scramble(x)
    y[13]^=1
    assert np.flatnonzero(Scrambler().descramble(y)).tolist()==[13]

@pytest.mark.parametrize("kwargs",[{"seed":0},{"seed":128},{"width":1},{"taps":(1,2)},{"taps":(0,7)}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Scrambler(**kwargs)

def test_invalid_input():
    s=Scrambler()
    with pytest.raises(ValueError):
        s.scramble([0,2])
    with pytest.raises(ValueError):
        s.sequence(-1)
    assert s.state==s.seed
