from adaptive_sdr.intelligence.modulation_dataset import generate


def test_dataset():
    a = list(generate([0,30],symbols=64,repeats=2))
    assert len(a)==60
    assert a==list(generate([0,30],symbols=64,repeats=2))
    assert len({(r["modulation"],r["snr_db"],r["seed"]) for r in a})==len(a)
    assert all(0<=r["ber"]<=1 and r["source"]=="simulation" and r["bits"]==64*r["bits_per_symbol"] for r in a)
    assert any(r["modulation"]=="4096-QAM" for r in a)
