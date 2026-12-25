"""Automated repeated trials through the real session + PHY code (SIMULATED channel) -> CSV.

python -m ext.trials [trials] [snr_db]
"""
import csv, os, sys, tempfile, time
from pathlib import Path
import numpy as np
from . import __name__ as _  # noqa: F401
import asdr_mm_link as link
import test_integration as T


def run(trials=5, snr=25.0, path="trials.csv"):
    rows = []
    for wave, coded in T.PROFILES:
        for mod in T.MODS:
            for n in range(trials):
                T.configure(wave, coded)
                with tempfile.TemporaryDirectory() as d:
                    tx, rx = link.TxSession("a.jpg", T.DATA, mod), link.RxSession(Path(d), fresh=True)
                    f = tx.next_frame()
                    w = link.frame_waveform(f["info"], f["ids"], tx.data, f["symbols"])[0]
                    t0 = time.time()
                    rep = rx.process_capture(T.channel(w, snr=snr, seed=n))
                    dt = time.time() - t0
                    q = (rep or {}).get("quality", {}).get(mod, {})
                    data = (rep or {}).get("data") or {}
                    rows.append(dict(waveform=wave, fec=coded, mod=mod, snr_db=snr, trial=n,
                                     recovered=bool(rep and rep.get("done")), ber_pre_fec=q.get("ber"),
                                     per=1 - data["ok"] / data["slots"] if data.get("slots") else 1.0,
                                     evm_snr_db=q.get("evm_snr_db"), air_s=round(len(w) / link.P.RATE, 4),
                                     decode_s=round(dt, 2)))
            last = rows[-trials:]
            print(wave, "fec=" + coded, mod, "recovered", sum(r["recovered"] for r in last), "/", trials, flush=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 5, float(sys.argv[2]) if len(sys.argv) > 2 else 25.0)
