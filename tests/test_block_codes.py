import numpy as np
import pytest
from itertools import combinations
from adaptive_sdr.phy.block_codes import hamming_encode,hamming_decode,bch_encode,bch_decode

@pytest.mark.parametrize("v",range(16))
def test_hamming(v):
    d=np.array([(v>>i)&1 for i in range(4)])
    c=hamming_encode(d)
    np.testing.assert_array_equal(hamming_decode(c)[0],d)
    for i in range(7):
        e=c.copy(); e[i]^=1
        out,corrected=hamming_decode(e)
        assert corrected
        np.testing.assert_array_equal(out,d)

@pytest.mark.parametrize("v",[0,1,42,85,127])
def test_bch(v):
    d=np.array([(v>>i)&1 for i in range(7)])
    c=bch_encode(d)
    for w in (0,1,2):
        for positions in combinations(range(15),w):
            e=c.copy()
            for i in positions:
                e[i]^=1
            out,count=bch_decode(e)
            assert count==w
            np.testing.assert_array_equal(out,d)

def test_invalid():
    with pytest.raises(ValueError):
        hamming_encode([0,1])
    with pytest.raises(ValueError):
        bch_encode([2]*7)
