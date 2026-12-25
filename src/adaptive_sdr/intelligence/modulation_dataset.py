"""Reproducible symbol-level AWGN dataset; not hardware measurements."""
from . import __name__ as _package
from adaptive_sdr.phy.constellation import psk,qam
from adaptive_sdr.phy.performance import awgn_trial,spectral_efficiency


def generate(snr_values=range(-5,46,5),symbols=2000,repeats=3,seed=42):
    if not isinstance(repeats,int) or repeats<1:
        raise ValueError("positive repeat count required")
    modes = [("BPSK",psk(2)),("QPSK",psk(4))]
    modes += [(f"{m}-PSK",psk(m)) for m in (8,16,32,64)]
    modes += [(f"{m}-QAM",qam(m)) for m in (16,32,64,128,256,512,1024,2048,4096)]
    for snr in snr_values:
        for repeat in range(repeats):
            for name,c in modes:
                trial_seed = seed+repeat
                row = awgn_trial(c,snr,symbols,trial_seed)
                yield dict(row,modulation=name,seed=trial_seed,channel="awgn",
                           source="simulation",snr_definition="Es/N0",
                           ideal_spectral_efficiency=spectral_efficiency(c.bits_per_symbol))
