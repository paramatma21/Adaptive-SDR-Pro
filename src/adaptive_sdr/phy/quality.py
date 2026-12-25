"""Reference pilot quality metrics and bounded convergence monitoring."""
from collections import deque
import numpy as np
from .synchronization import _vector


def pilot_quality(received,reference):
    y,x=_vector(received),_vector(reference)
    if y.shape!=x.shape:
        raise ValueError("pilot length mismatch")
    power=float(np.mean(abs(x)**2))
    if power<=0:
        raise ValueError("zero reference power")
    error=float(np.mean(abs(y-x)**2))
    return {"evm_rms":float(np.sqrt(error/power)),
            "effective_snr_db":float(10*np.log10(power/error)) if error>0 else float("inf"),
            "reference_power":power,"error_power":error}


class QualityMonitor:
    def __init__(self,window=32):
        if not isinstance(window,int) or window<1:
            raise ValueError("invalid window")
        self.records=deque(maxlen=window)

    def update(self,received,reference,cfo_hz=0.0,timing_error_samples=0.0,clock_ppm=0.0):
        if not np.isfinite([cfo_hz,timing_error_samples,clock_ppm]).all():
            raise ValueError("invalid synchronization metrics")
        row=pilot_quality(received,reference)
        row.update(cfo_hz=float(cfo_hz),timing_error_samples=float(timing_error_samples),clock_ppm=float(clock_ppm))
        self.records.append(row)
        return row.copy()

    def summary(self):
        if not self.records:
            raise ValueError("no observations")
        p=float(np.mean([r["reference_power"] for r in self.records]))
        e=float(np.mean([r["error_power"] for r in self.records]))
        return {"blocks":len(self.records),"evm_rms":float(np.sqrt(e/p)),
                "effective_snr_db":float(10*np.log10(p/e)) if e>0 else float("inf"),
                "mean_cfo_hz":float(np.mean([r["cfo_hz"] for r in self.records])),
                "timing_error_rms_samples":float(np.sqrt(np.mean([r["timing_error_samples"]**2 for r in self.records]))),
                "mean_clock_ppm":float(np.mean([r["clock_ppm"] for r in self.records])),
                "error_power_change":self.records[-1]["error_power"]-self.records[0]["error_power"]}
