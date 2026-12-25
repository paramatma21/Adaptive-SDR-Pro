"""RF-reported USRP identity (NOT authenticated: protected by CRC only) and its monitor window."""
import re, subprocess, time

REMOTE = None  # (model, serial, monotonic time) of the latest remote report

def remote_row(expected):
    if not REMOTE: return ("Expected USRP B210 serial", expected + "  (EXPECTED)", None)
    old = " - STALE" if time.monotonic() - REMOTE[2] > 120 else ""
    return ("Remote USRP (RF-reported, unauthenticated)", REMOTE[0] + " " + REMOTE[1] + old, None)

def local(serial):
    """Read this B210's identity through UHD, not a hard-coded serial or a radio guess.

    The GUI/launcher passes the Radioconda bin directories in PATH.  A failure
    must report unknown rather than making a false local-device claim.
    """
    try:
        run = subprocess.run(["uhd_find_devices", "--args", "serial=" + str(serial)],
                             capture_output=True, text=True, timeout=30,
                             encoding="utf-8", errors="replace")
        out = (run.stdout or "") + "\n" + (run.stderr or "")
    except (OSError, subprocess.SubprocessError):
        out = ""
    found_serial = re.search(r"\bserial:\s*([A-Za-z0-9_-]+)", out, flags=re.I)
    model = re.search(r"\bproduct:\s*([A-Za-z0-9_-]+)", out, flags=re.I)
    dev = ({"model": model.group(1), "serial": found_serial.group(1)}
           if found_serial and model and found_serial.group(1).upper() == str(serial).upper()
           else None)
    say("local", dev["model"], dev["serial"]) if dev else say("nolocal")
    return dev

def say(*f):
    print("IDENTITY|" + "|".join(str(x)[:24] for x in f), flush=True)

def valid(d):
    """Accept only compact, nonempty RF-reported labels (NOT cryptographic authentication)."""
    if not isinstance(d, dict):
        return None
    m, serial = d.get("model"), d.get("serial")
    if not all(isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", v) for v in (m, serial)):
        return None
    return {"model": m, "serial": serial}

class Monitor:
    LOST_AFTER = 120  # seconds without a valid frame from the other laptop
    def __init__(self, widget, me):
        import tkinter as tk
        self.w = tk.Toplevel(widget); self.w.title("USRP wireless monitor")
        self.v = [tk.StringVar() for _ in range(3)]
        for i, col in ((0, 0), (1, 2)):
            tk.Label(self.w, textvariable=self.v[i], relief="ridge", width=34, height=7).grid(row=0, column=col, padx=6, pady=6)
        tk.Label(self.w, text="Data  1 → 2\nFeedback  1 ← 2").grid(row=0, column=1)
        tk.Label(self.w, textvariable=self.v[2], justify="left").grid(row=1, column=0, columnspan=3)
        self.me, self.local, self.remote, self.last, self.stamp, self.state = me, None, None, None, "", []
        self.tick()

    def feed(self, line):
        f = line.strip().split("|")
        global REMOTE
        if (len(f) < 2 or f[0] != "IDENTITY" or
                f[1] not in ("local", "nolocal", "remote", "probe", "data", "feedback", "ack") or
                (f[1] in ("local", "remote") and len(f) < 4)):
            return
        if f[1] in ("local", "nolocal"): REMOTE, self.remote, self.last, self.stamp, self.state = None, None, None, "", []
        if f[1] == "remote": REMOTE = (f[2], f[3], time.monotonic())
        if f[1] == "local": self.local = f[2:4]
        elif f[1] == "nolocal": self.local = None
        else:
            self.last, self.stamp = time.monotonic(), time.strftime("%H:%M:%S")
            if f[1] == "remote": self.remote = f[2:4]
            text = {"probe": "CHANNEL SOUNDING RECEIVED (no file data)",
                    "data": "WIRELESS DATA RECEIVED", "feedback": "FEEDBACK RECEIVED\nWIRELESS COMMUNICATION CONFIRMED",
                    "ack": "Laptop 1 acknowledged our feedback\nWIRELESS COMMUNICATION CONFIRMED"}.get(f[1])
            if text and text not in self.state: self.state.append(text)
        self.draw()

    def draw(self):
        here = "LOCAL USRP DETECTED\n%s  %s" % tuple(self.local) if self.local else "Local USRP not detected yet"
        there = "REMOTE USRP IDENTITY RECEIVED\n%s  %s\n(remote-reported, not authenticated)" % tuple(self.remote) if self.remote else "WAITING FOR REMOTE USRP"
        cards = [here, there] if self.me == 1 else [there, here]
        for i in (0, 1): self.v[i].set(f"Laptop {i+1}\n\n{cards[i]}")
        lost = self.last and time.monotonic() - self.last > self.LOST_AFTER
        self.v[2].set("CONNECTION LOST" if lost else "\n".join(self.state) or "No valid RF frame yet")
        if self.stamp: self.v[2].set(self.v[2].get() + "\nLast valid RF frame: " + self.stamp)
        if lost: self.state = []

    def tick(self):
        self.draw(); self.w.after(2000, self.tick)
