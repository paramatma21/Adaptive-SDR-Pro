"""Windows radio-Python lookup and subprocess setup (no imports of GNU Radio here)."""
from pathlib import Path
import os
import subprocess
import sys

BASE = Path(__file__).resolve().parent

def _candidates():
    choices = [BASE / "runtime" / "python.exe", os.environ.get("ASDR_PYTHON")]
    if os.environ.get("CONDA_PREFIX"):
        choices.append(Path(os.environ["CONDA_PREFIX"]) / "python.exe")
    if os.environ.get("USERPROFILE"):
        choices.append(Path(os.environ["USERPROFILE"]) / "radioconda" / "python.exe")
    choices.extend([r"C:\ProgramData\radioconda\python.exe", sys.executable])
    seen=set()
    for item in choices:
        if not item: continue
        candidate=Path(item)
        if str(candidate).casefold() in seen: continue
        seen.add(str(candidate).casefold())
        if candidate.is_file(): yield candidate

def radio_environment(python):
    env=os.environ.copy()
    prefix=Path(python).parent
    bindirs=[prefix / "Library" / "bin", prefix / "Scripts", prefix / "DLLs", prefix]
    env["PATH"]=os.pathsep.join(str(p) for p in bindirs if p.exists())+os.pathsep+env.get("PATH", "")
    return env

def discover(require_gnuradio=True):
    errors=[]
    code="import numpy, scipy, tkinter; from gnuradio import gr, uhd" if require_gnuradio else "import numpy, scipy, tkinter"
    for python in _candidates():
        try:
            r=subprocess.run([str(python),"-c",code],capture_output=True,text=True,
                             timeout=45,env=radio_environment(python))
        except (OSError,subprocess.TimeoutExpired) as exc:
            errors.append(f"{python}: {exc}")
            continue
        if r.returncode==0: return python,radio_environment(python)
        errors.append(f"{python}: {(r.stderr or r.stdout)[-300:].strip()}")
    raise RuntimeError("Compatible GNU Radio radioconda Python was not found. Run CHECK_THIS_PC.bat.\n"+
                       "\n".join(errors))

# Only read these defaults when building a command; does not contact hardware.
def tx_command(python, file, mode, serial="36C3FB3", ai_enable="BPSK,QPSK,16QAM", dry_run=False):
    if mode not in ("auto", "BPSK", "QPSK", "16QAM"):
        raise ValueError("Unsupported modulation")
    file=Path(file).expanduser().resolve()
    if not file.is_file(): raise ValueError("Select an existing image, audio or video file")
    cmd=[str(python),"-u",str(BASE / "asdr_mm_tx.py"),"--file",str(file),"--mod",mode,
         "--serial",serial,"--gain","50","--fb-rx-gain","40","--capture-seconds","18",
         "--fb-seconds","10","--frame-seconds",("4" if mode in ("16QAM","64QAM") or (mode=="auto" and "16QAM" in ai_enable) else "10"),"--yes"]
    if mode=="auto": cmd.extend(["--ai-enable",ai_enable])
    if dry_run: cmd.append("--dry-run")
    return cmd

def rx_command(python,serial="36C3FE5",dry_run=False):
    cmd=[str(python),"-u",str(BASE / "asdr_mm_rx.py"),"--serial",serial,
         "--gain","40","--fb-gain","40","--capture-seconds","18",
         "--fb-seconds","10","--fresh","--yes"]
    if dry_run: raise ValueError("RX GUI does not have a dry-run mode; use the offline tests")
    return cmd

def apply_timing(cmd, rate):
    """Set the capture/feedback/listen windows of a TX or RX command for the selected sample rate."""
    import asdr_rate
    capture_s, fb_s, listen_s = asdr_rate.timing(rate)
    values = {"--capture-seconds": capture_s, "--fb-seconds": fb_s}
    out = list(cmd)
    for flag, value in values.items():
        if flag in out:
            out[out.index(flag) + 1] = str(value)
    if any(str(x).endswith("asdr_mm_tx.py") for x in out):
        out += ["--listen-seconds", str(listen_s)]
    return out


def add_phy_controls(gui, parent):
    """Waveform / FEC / encryption / dataset selectors shared by both dashboards (applied at next Start)."""
    import json
    import tkinter as tk
    from tkinter import ttk
    base = Path(__file__).resolve().parent
    store = base / "phy_gui.json"
    try:
        saved = json.loads(store.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            saved = {}
    except (OSError, ValueError):
        saved = {}
    wave = saved.get("waveform") if saved.get("waveform") in ("sc", "ofdm") else "sc"
    gui.v_waveform = tk.StringVar(value=wave)
    gui.v_fec = tk.BooleanVar(value=saved.get("fec") is True)
    gui.v_key = tk.StringVar(value=str(saved.get("key_file", "")))
    gui.v_dataset = tk.BooleanVar(value=saved.get("dataset") is True)

    def save(*_):
        try:
            store.write_text(json.dumps({"waveform": gui.v_waveform.get(), "fec": bool(gui.v_fec.get()),
                                         "key_file": str(gui.v_key.get()), "dataset": bool(gui.v_dataset.get())}),
                             encoding="utf-8")
        except (OSError, TypeError, ValueError):
            pass

    for variable in (gui.v_waveform, gui.v_fec, gui.v_key, gui.v_dataset):
        variable.trace_add("write", save)
    row = ttk.Frame(parent)
    row.pack(fill="x", pady=(4, 0))
    ttk.Label(row, text="Waveform:").pack(side="left")
    ttk.Combobox(row, textvariable=gui.v_waveform, values=("sc", "ofdm"), state="readonly", width=6).pack(side="left", padx=4)
    ttk.Checkbutton(row, text="FEC", variable=gui.v_fec).pack(side="left", padx=4)
    ttk.Checkbutton(row, text="Record RF dataset", variable=gui.v_dataset).pack(side="left", padx=4)
    key_row = ttk.Frame(parent)
    key_row.pack(fill="x", pady=(4, 0))
    ttk.Label(key_row, text="Key file (blank = no encryption):").pack(side="left")
    ttk.Entry(key_row, textvariable=gui.v_key, width=30).pack(side="left", padx=4)
    ttk.Label(parent, text="Waveform, FEC and key must match on both laptops.").pack(anchor="w")


def phy_environment(gui, env):
    """Environment of the radio process for the selected options."""
    env = dict(env)
    env["ASDR_WAVEFORM"] = "ofdm" if str(gui.v_waveform.get()) == "ofdm" else "sc"
    env["ASDR_FEC"] = "1" if gui.v_fec.get() is True else "0"
    key = str(gui.v_key.get()).strip()
    env.pop("ASDR_KEY_FILE", None)
    if key:
        env["ASDR_KEY_FILE"] = key
    env.pop("ASDR_DATASET", None)
    if gui.v_dataset.get() is True:
        env["ASDR_DATASET"] = str(Path(__file__).resolve().parent / "rf_dataset.jsonl")
    return env


def stop_process_tree(proc):
    if proc is None or proc.poll() is not None: return
    if os.name=="nt":
        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)
    else:
        proc.terminate()
