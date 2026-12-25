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

def stop_process_tree(proc):
    if proc is None or proc.poll() is not None: return
    if os.name=="nt":
        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)
    else:
        proc.terminate()
