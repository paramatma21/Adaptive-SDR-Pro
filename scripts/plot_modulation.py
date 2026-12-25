"""Generate simulated modulation diagnostics without RF hardware."""
from pathlib import Path
import numpy as np
from adaptive_sdr.phy.constellation import psk,qam
from adaptive_sdr.phy.channel import awgn
from adaptive_sdr.phy.pulse import shape
from adaptive_sdr.phy.performance import awgn_trial
from adaptive_sdr.phy.visualization import constellation_plot,spectrum_plot,eye_plot,ber_plot


def main():
    out = Path("results/modulation")
    out.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(42)
    c = qam(64)
    x = c.modulate(rng.integers(0,2,6000))
    y = awgn(x,20,rng)
    wave = shape(x)
    trials = {name:[awgn_trial(c,s,10000) for s in range(0,41,5)] for name,c in [("BPSK",psk(2)),("QPSK",psk(4)),("16-QAM",qam(16)),("64-QAM",qam(64)),("256-QAM",qam(256))]}
    for name,fig in [("constellation",constellation_plot(c.points,y)),("spectrum",spectrum_plot(wave,4e6)),("eye",eye_plot(wave,4,24)),("ber",ber_plot(trials))]:
        fig.savefig(out/(name+".png"),dpi=150)
    print("Plots saved to",out.resolve())


if __name__=="__main__":
    main()
