"""Headless diagnostic plots from actual simulated IQ and error measurements."""
import numpy as np
from scipy.signal import welch
from matplotlib.figure import Figure


def constellation_plot(reference, received):
    fig = Figure(figsize=(6,5))
    ax = fig.subplots()
    a,b = np.asarray(reference),np.asarray(received)
    ax.scatter(b.real,b.imag,s=5,alpha=0.35,label="Received")
    ax.scatter(a.real,a.imag,s=22,marker="+",label="Reference")
    ax.set(xlabel="I",ylabel="Q",title="Constellation")
    ax.set_aspect("equal")
    ax.legend()
    return fig


def spectrum_plot(iq,sample_rate):
    x = np.asarray(iq)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(sample_rate) or sample_rate<=0:
        raise ValueError("invalid IQ or sample rate")
    f,p = welch(x,fs=sample_rate,nperseg=min(1024,len(x)),return_onesided=False)
    fig = Figure(figsize=(7,4))
    ax = fig.subplots()
    ax.plot(np.fft.fftshift(f),10*np.log10(np.maximum(np.fft.fftshift(p),1e-300)))
    ax.set(xlabel="Baseband frequency (Hz)",ylabel="PSD (dB/Hz)",title="Power spectral density")
    return fig


def eye_plot(iq,sps,offset=0,max_traces=100):
    x = np.asarray(iq)
    if x.ndim!=1 or not isinstance(sps,int) or sps<2 or offset<0 or max_traces<1 or len(x)<offset+2*sps:
        raise ValueError("invalid eye diagram parameters")
    fig = Figure(figsize=(7,5))
    axes = fig.subplots(2,1)
    for i in range(offset,min(len(x)-2*sps+1,offset+max_traces*sps),sps):
        for ax,y in zip(axes,(x.real,x.imag)):
            ax.plot(np.arange(2*sps)/sps,y[i:i+2*sps],alpha=.15)
    axes[0].set_ylabel("I")
    axes[1].set(xlabel="Symbol periods",ylabel="Q")
    return fig


def ber_plot(trials):
    fig = Figure(figsize=(7,4))
    ax = fig.subplots()
    for name,rows in trials.items():
        rows = sorted(rows,key=lambda r:r["snr_db"])
        positive = [r for r in rows if r["ber"]>0]
        ax.semilogy([r["snr_db"] for r in positive],[r["ber"] for r in positive],marker="o",label=name)
        zero = [r for r in rows if r["ber"]==0]
        if zero:
            ax.scatter([r["snr_db"] for r in zero],[1-0.05**(1/r["bits"]) for r in zero],marker="v",label=name+" zero errors: nominal 95% upper bound")
    ax.set(xlabel="Es/N0 (dB)",ylabel="BER",title="Simulated AWGN bit errors")
    ax.legend()
    return fig
