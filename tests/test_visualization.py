import numpy as np
from adaptive_sdr.phy.visualization import constellation_plot,spectrum_plot,eye_plot,ber_plot


def test_plots(tmp_path):
    x = np.exp(2j*np.pi*np.arange(256)/16)
    figures = [constellation_plot(x[:4],x),spectrum_plot(x,48000),eye_plot(x,8),ber_plot({"test":[{"snr_db":0,"ber":0.1,"bits":100},{"snr_db":20,"ber":0,"bits":100}]})]
    for i,fig in enumerate(figures):
        path = tmp_path / f"plot{i}.png"
        fig.savefig(path)
        assert path.stat().st_size>1000
